// Forward time by shape, at a given cache position, with the pipeline's thread settings.
// The cache is filled to POS first (layers 0-14 write KV), then every shape is timed REPS
// times, the shapes interleaved, and the median, the 10th and 90th percentile are printed.
// A shape is ROWS[:OUT[:THREADS]] (OUT rows with logits, default ROWS; THREADS default 3):
// "4" is a 4-row verify on 3 threads, "12:5:4" a first pass of 12 tokens with 5 logits rows
// on 4 threads (the question's tail and 4 stale drafts, decision 0019). A fourth field r or a
// screens row 0 first and then rejects (r: rows 1.. not screened) or accepts (a) the rest.
// With DUMP set, the candidates and hidden states of every timed forward are written there
// (raw bits), so two builds can be compared with cmp.
//
// usage: fwd_bench model.g4w POS REPS SHAPE... [--gemv N] [--dump FILE]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../src/model.h"
#include "../src/threadpool.h"
using namespace g4;

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: fwd_bench model.g4w POS REPS SHAPE... [--gemv N] [--dump FILE]\n"); return 2; }
    const int pos = atoi(argv[2]), reps = atoi(argv[3]);
    struct Shape { int n, out, nth; char two; std::vector<double> t; };
    std::vector<Shape> shapes;
    int gemv = 2;
    FILE *dump = nullptr;
    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--gemv" && i + 1 < argc) { gemv = atoi(argv[++i]); continue; }
        if (a == "--dump" && i + 1 < argc) { dump = fopen(argv[++i], "wb"); if (!dump) { perror(argv[i]); return 2; } continue; }
        Shape s{0, -1, 3, 0, {}};
        if (sscanf(a.c_str(), "%d:%d:%d:%c", &s.n, &s.out, &s.nth, &s.two) < 1 || s.n < 1) { fprintf(stderr, "bad shape %s\n", a.c_str()); return 2; }
        if (s.out < 0) s.out = std::min(s.n, kMaxOut);
        shapes.push_back(s);
    }
    ThreadPool pool(4);
    ModelOptions mo;
    mo.gemv_threads = gemv;
    mo.ctx = std::max(4096, pos + 256);
    Model m(argv[1], pool, mo);
    uint32_t rng = 12345;
    auto tok = [&] { rng = rng * 1664525u + 1013904223u; return (int32_t)(1000 + (rng >> 8) % 60000); };
    std::vector<int32_t> fill(pos);
    for (auto &t : fill) t = tok();
    if (pos > 0) m.forward(fill.data(), pos, 0, 0, nullptr, 4);
    Candidates out[kMaxOut];
    const Model::MoreRows reject = [](const Candidates &) { return false; }, accept = [](const Candidates &) { return true; };
    auto more = [&](const Shape &s) { return s.two == 'r' ? &reject : s.two == 'a' ? &accept : nullptr; };
    std::vector<int32_t> toks(256);
    for (auto &t : toks) t = tok();
    // two untimed passes over all shapes: the weights' pages are mapped, the scratch is touched
    for (int w = 0; w < 2; w++)
        for (auto &s : shapes) m.forward(toks.data(), s.n, pos, s.out, out, s.nth, more(s));
    for (int r = 0; r < reps; r++) {
        for (size_t k = 0; k < shapes.size(); k++) {
            Shape &s = shapes[(r % 2) ? shapes.size() - 1 - k : k];   // alternate the order
            double t0 = now_ms();
            m.forward(toks.data(), s.n, pos, s.out, out, s.nth, more(s));
            s.t.push_back(now_ms() - t0);
            if (dump) {
                for (int o = 0; o < s.out; o++) {
                    fwrite(m.hidden(o), sizeof(float), kEmbd, dump);
                    for (auto &c : out[o].top) { fwrite(&c.first, 4, 1, dump); fwrite(&c.second, 4, 1, dump); }
                }
            }
        }
    }
    if (dump) fclose(dump);
    printf("pos %d, gemv threads %d, %d reps (ms: median [p10, p90])\n", pos, gemv, reps);
    for (auto &s : shapes) {
        std::sort(s.t.begin(), s.t.end());
        auto q = [&](double f) { return s.t[std::min(s.t.size() - 1, (size_t)(f * (s.t.size() - 1) + 0.5))]; };
        printf("  %2d rows, %d out, %d threads%s: %7.2f [%7.2f, %7.2f]\n", s.n, s.out, s.nth, s.two == 'r' ? " row0-reject" : s.two == 'a' ? " row0-accept" : "", q(0.5), q(0.1), q(0.9));
    }
}
