#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../src/model.h"
#include "../src/threadpool.h"
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    g4::ThreadPool pool(4); g4::ModelOptions mo; mo.gemv_threads = argc > 7 ? atoi(argv[7]) : 0; g4::Model m(argv[1], pool, mo);
    int n = atoi(argv[2]), reps = atoi(argv[3]), lg = atoi(argv[4]), nth = argc > 5 ? atoi(argv[5]) : 4, pos = argc > 6 ? atoi(argv[6]) : 100;
    std::vector<int32_t> toks(n); for (int i = 0; i < n; i++) toks[i] = 1000 + i * 7;
    g4::Candidates c[8];
    double best = 1e9;
    for (int r = 0; r < reps; r++) { double a = ms(); m.forward(toks.data(), n, pos, lg ? std::min(n, 8) : 0, c, nth); best = std::min(best, ms() - a); }
    printf("n=%d pos=%d nth=%d logits=%d best %.1f ms\n", n, pos, nth, lg, best);
}
