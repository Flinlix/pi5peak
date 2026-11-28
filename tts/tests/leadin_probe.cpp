// The silent lead-in frames made from fewer words (not exact; a pipeline policy for the owner to
// decide, decision 0015). A: an utterance started on the first 4 words, as the pipeline does.
// B<W>: started on the first W words, its frames 0 and 1 made with them (while the language model
// writes words W+1 to 4), then extended to 4 words; from frame 2 on it has the text A has.
//
//   leadin_probe time MODEL VOICE LANG SENTENCES REPS
//     4 threads: A from start_partial(4 words) until frames 1 and 2 are out; B<W> from
//     extend(4 words) until frame 2 is out (frames 0 and 1 made before). Medians.
//   leadin_probe listen MODEL VOICE LANG SENTENCES OUT_DIR KEY_FILE
//     Per sentence (the first 8) and W in 1, 2: a blind pair OUT_DIR/pNN_x.wav and OUT_DIR/pNN_y.wav, A and B<W>
//     in random order; KEY_FILE says which is which. Words arrive one every 100 ms after the
//     fourth, each frame made with the words that have arrived when it plays (80 ms a frame).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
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
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }

// the words frame f has (frames 0 and 1 of B<W>: W; else 4 and one more every 100 ms)
static size_t words_at(int f, int W, size_t n) {
    if (W && f < 2) return W;
    return std::min(n, (size_t)4 + (size_t)(f * 80 / 100));
}

static std::vector<float> speak(Synth &s, const std::vector<std::string> &w, int W, uint64_t seed) {
    Noise nz(0.3f, seed);
    std::vector<float> pcm, buf(kFrameSamples);
    size_t have = words_at(0, W, w.size());
    auto u = s.start_partial(join(w, have), nz);
    bool final = false;
    for (int f = 0; f < 3000; f++) {
        const size_t now = words_at(f, W, w.size());
        if (!final && now != have) { have = now; final = have == w.size(); u->extend(join(w, have), final); }
        const int n = u->next(buf.data());
        if (n == 0) break;
        pcm.insert(pcm.end(), buf.begin(), buf.begin() + n);
    }
    return pcm;
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: leadin_probe time|listen MODEL VOICE LANG SENTENCES REPS|OUT_DIR KEY_FILE\n"); return 2; }
    const std::string mode = argv[1];
    Lang lang;
    if (!parse_lang(argv[4], lang)) { fprintf(stderr, "unknown language %s\n", argv[4]); return 2; }
    std::vector<std::vector<std::string>> sents;
    { std::ifstream f(argv[5]); std::string l; while (std::getline(f, l)) { auto w = words_of(normalize_text(l, lang)); if (w.size() >= 8) sents.push_back(w); } }
    Synth s(argv[2], 4, true, 0.f, 0);
    s.set_voice(argv[3]);
    std::vector<float> buf(kFrameSamples);
    if (mode == "time") {
        const int reps = atoi(argv[6]);
        std::vector<double> a1, a2, b[3];
        for (int r = 0; r < reps; r++)
            for (size_t i = 0; i < sents.size(); i++) {
                const auto &w = sents[i];
                {
                    Noise nz(0.3f, 1000 + i);
                    auto t0 = clk::now();
                    auto u = s.start_partial(join(w, 4), nz);
                    u->next(buf.data());
                    u->next(buf.data()); a1.push_back(ms(t0, clk::now()));
                    u->next(buf.data()); a2.push_back(ms(t0, clk::now()));
                }
                for (int W : {1, 2}) {
                    Noise nz(0.3f, 1000 + i);
                    auto u = s.start_partial(join(w, W), nz);
                    u->next(buf.data());
                    u->next(buf.data());
                    auto t0 = clk::now();
                    u->extend(join(w, 4), false);
                    u->next(buf.data());
                    b[W].push_back(ms(t0, clk::now()));
                }
            }
        printf("A  (start on 4 words): frame 1 out after %.1f ms, frame 2 after %.1f ms (median of %zu)\n", median(a1), median(a2), a2.size());
        for (int W : {1, 2})
            printf("B%d (frames 0-1 on %d word%s): extend to 4 words and frame 2 out after %.1f ms\n", W, W, W > 1 ? "s" : "", median(b[W]));
        return 0;
    }
    if (mode != "listen" || argc < 8) { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }
    const std::string out = argv[6];
    FILE *key = fopen(argv[7], "w");
    if (!key) { fprintf(stderr, "cannot write %s\n", argv[7]); return 1; }
    std::mt19937 rng(std::random_device{}());
    int pair = 0;
    for (size_t i = 0; i < sents.size() && i < 8; i++)   // 8 sentences, 16 pairs
        for (int W : {1, 2}) {
            pair++;
            auto A = speak(s, sents[i], 0, 1000 + i), B = speak(s, sents[i], W, 1000 + i);
            const bool swap = rng() & 1;
            char px[64], py[64];
            snprintf(px, sizeof px, "/p%02d_x.wav", pair); snprintf(py, sizeof py, "/p%02d_y.wav", pair);
            write_wav(out + px, swap ? B : A, kSampleRate);
            write_wav(out + py, swap ? A : B, kSampleRate);
            fprintf(key, "p%02d: x = %s, y = %s (sentence %zu: %s)\n", pair, swap ? ("B" + std::to_string(W)).c_str() : "A",
                    swap ? "A" : ("B" + std::to_string(W)).c_str(), i + 1, join(sents[i], sents[i].size()).c_str());
        }
    fclose(key);
    printf("%d pairs in %s\n", pair, out.c_str());
    return 0;
}
