// The engine's first audio and frame costs as the pipeline uses them, and the outputs that a
// change must leave bit for bit (make build/bench_start).
//
//   bench_start dump MODEL VOICE LANG SENTENCES OUT_DIR
//     For each sentence (one per line) and 1 and 4 threads: OUT_DIR/<i>_whole_t<n>.f32, the
//     samples of start(sentence), and OUT_DIR/<i>_part_t<n>.f32, an utterance started on its first
//     2 words and extended by one word every 2 frames (the last one final). Seed 1000 + i.
//   bench_start time MODEL VOICE LANG SENTENCES REPS
//     Per sentence and repetition, medians over all (p25-p75 beside them):
//     4 threads: start_partial(first 4 words) and start(sentence), the time until frames 0, 1, 2
//     are out (from the start call); 1 thread (set_threads(1) of a 4-thread Synth, as the
//     pipeline after its boost): start(sentence) until frame 0, a steady frame, extend() after 10
//     and after 30 frames (by 3 words each) and the frame after it.
// The caller runs on core 0, the pool's workers on cores 1-3.
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "normalize.h"
#include "synth.h"
using namespace p40;

using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

static std::vector<std::string> words_of(const std::string &s) {
    std::vector<std::string> w; std::stringstream ss(s); std::string x;
    while (ss >> x) w.push_back(x);
    return w;
}
static std::string join(const std::vector<std::string> &w, size_t n) {
    std::string o;
    for (size_t i = 0; i < n && i < w.size(); i++) { if (i) o += ' '; o += w[i]; }
    return o;
}

struct Stat {
    explicit Stat(const char *n) : name(n) {}
    const char *name;
    std::vector<double> v;
    void print() const {
        if (v.empty()) return;
        std::vector<double> s = v;
        std::sort(s.begin(), s.end());
        auto q = [&](double p) { return s[(size_t)(p * (s.size() - 1) + 0.5)]; };
        printf("%-28s median %7.2f ms  (p25 %7.2f, p75 %7.2f, n %zu)\n", name, q(0.5), q(0.25), q(0.75), s.size());
    }
};

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: bench_start dump|time MODEL VOICE LANG SENTENCES OUT_DIR|REPS\n"); return 2; }
    const std::string mode = argv[1];
    Lang lang;
    if (!parse_lang(argv[4], lang)) { fprintf(stderr, "unknown language %s\n", argv[4]); return 2; }
    std::vector<std::string> sents;
    { std::ifstream f(argv[5]); std::string l; while (std::getline(f, l)) if (!l.empty()) sents.push_back(normalize_text(l, lang)); }
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(0, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    const char *bf = getenv("P40_MIMI_BF16");   // the bf16 option (decision 0014), for its measurement
    Synth s(argv[2], 4, true, 0.f, 0, bf && *bf == '1');
    s.normalize = [lang](const std::string &t) { return normalize_text(t, lang); };
    s.set_voice(argv[3]);
    std::vector<float> buf(kFrameSamples);

    if (mode == "dump") {
        const std::string out = argv[6];
        for (size_t i = 0; i < sents.size(); i++) {
            const auto w = words_of(sents[i]);
            for (int th : {1, 4}) {
                s.set_threads(th);
                auto save = [&](const char *kind, const std::vector<float> &pcm) {
                    const std::string p = out + "/" + std::to_string(i) + "_" + kind + "_t" + std::to_string(th) + ".f32";
                    FILE *f = fopen(p.c_str(), "wb");
                    if (!f || fwrite(pcm.data(), 4, pcm.size(), f) != pcm.size()) { fprintf(stderr, "cannot write %s\n", p.c_str()); exit(1); }
                    fclose(f);
                };
                {
                    Noise nz(0.3f, 1000 + i);
                    std::vector<float> pcm;
                    auto u = s.start(sents[i], nz);
                    for (int n; (n = u->next(buf.data())) > 0;) pcm.insert(pcm.end(), buf.begin(), buf.begin() + n);
                    save("whole", pcm);
                }
                {
                    Noise nz(0.3f, 1000 + i);
                    std::vector<float> pcm;
                    size_t have = std::min<size_t>(2, w.size());
                    auto u = s.start_partial(join(w, have), nz);
                    bool final = false;
                    for (int f = 0; f < 3000; f++) {
                        if (!final && f % 2 == 1) {
                            if (have < w.size()) have++;
                            final = have == w.size();
                            u->extend(join(w, have), final);
                        }
                        const int n = u->next(buf.data());
                        if (n == 0) break;
                        pcm.insert(pcm.end(), buf.begin(), buf.begin() + n);
                    }
                    save("part", pcm);
                }
            }
            printf("%zu: %s\n", i, sents[i].c_str());
        }
        return 0;
    }
    if (mode != "time") { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }
    const int reps = atoi(argv[6]);
    Stat p0{"4t partial: frame 0"}, p1{"4t partial: frame 1"}, p2{"4t partial: frame 2"};
    Stat w0{"4t whole: frame 0"}, w1{"4t whole: frame 1"}, w2{"4t whole: frame 2"};
    Stat o0{"1t whole: frame 0"}, of{"1t steady frame"}, e10{"1t extend after 10"}, e10n{"1t frame after it"},
         e30{"1t extend after 30"}, e30n{"1t frame after it (30)"};
    for (int r = 0; r < reps; r++)
        for (size_t i = 0; i < sents.size(); i++) {
            const auto w = words_of(sents[i]);
            if (w.size() < 11) continue;
            s.set_threads(4);
            for (int kind = 0; kind < 2; kind++) {
                Noise nz(0.3f, 1000 + i);
                Stat *st[3] = {kind ? &w0 : &p0, kind ? &w1 : &p1, kind ? &w2 : &p2};
                auto t0 = clk::now();
                auto u = kind ? s.start(sents[i], nz) : s.start_partial(join(w, 4), nz);
                for (int f = 0; f < 3; f++) { u->next(buf.data()); st[f]->v.push_back(ms(t0, clk::now())); }
            }
            s.set_threads(1);
            {
                Noise nz(0.3f, 1000 + i);
                auto t0 = clk::now();
                auto u = s.start(sents[i], nz);
                u->next(buf.data());
                o0.v.push_back(ms(t0, clk::now()));
            }
            {
                Noise nz(0.3f, 1000 + i);
                size_t have = 4;
                auto u = s.start_partial(join(w, have), nz);
                for (int f = 0; f < 40; f++) {
                    if (f == 10 || f == 30) {
                        have = std::min(w.size(), have + 3);
                        auto a = clk::now();
                        u->extend(join(w, have), false);
                        auto b = clk::now();
                        u->next(buf.data());
                        auto c = clk::now();
                        (f == 10 ? e10 : e30).v.push_back(ms(a, b));
                        (f == 10 ? e10n : e30n).v.push_back(ms(b, c));
                        continue;
                    }
                    auto a = clk::now();
                    u->next(buf.data());
                    if (f >= 3) of.v.push_back(ms(a, clk::now()));
                }
            }
        }
    for (const Stat *x : {&p0, &p1, &p2, &w0, &w1, &w2, &o0, &of, &e10, &e10n, &e30, &e30n}) x->print();
    return 0;
}
