// Microbenchmarks of the kernels at the model's shapes.
#include <chrono>
#include <cstdio>
#include <vector>
#include <random>
#include "p40/kernels.h"
#include "common/threadpool.h"
using namespace p40;
static double ms(std::chrono::steady_clock::time_point a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); }
int main() {
    std::mt19937 r(1); std::normal_distribution<float> nd;
    common::ThreadPool pool(4, 0);
    // flow LM step: 9 layers x (1536x512, 512x512, 2048x512, 512x2048), M = 1
    struct S { int N, K; } sh[] = {{1536, 512}, {512, 512}, {2048, 512}, {512, 2048}};
    std::vector<Q8Mat> W(36);
    for (int i = 0; i < 36; i++) { auto s = sh[i % 4]; std::vector<float> w((size_t)s.N * s.K); for (auto &v : w) v = nd(r); W[i].quantize(w.data(), s.N, s.K); }
    std::vector<float> x(2048 * 64), y(2048 * 64);
    for (auto &v : x) v = nd(r);
    for (int M : {1, 16}) for (int th : {1, 2, 4}) {
        double best = 1e9;
        for (int rep = 0; rep < 10; rep++) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 36; i++) { Q8Act a; a.quantize(x.data(), M, W[i].K); gemm_q8(a, W[i], y.data(), &pool, th); }
            best = std::min(best, ms(t0));
        }
        size_t bytes = 0; for (auto &w : W) bytes += w.g.size();
        printf("q8 flow step M=%d threads %d: %.2f ms (%.1f GB/s)\n", M, th, best, bytes / best / 1e6);
    }
    // Mimi-shaped f32 GEMMs
    struct G { int M, N, K; const char *n; } gs[] = {{16, 1536, 512, "tf in_proj"}, {16, 2048, 512, "tf lin1"}, {16, 512, 2048, "tf lin2"},
        {16, 512, 3584, "c0"}, {16, 3072, 512, "up1"}, {96, 128, 768, "r1a"}, {96, 1280, 256, "up2"}, {480, 64, 384, "r2a"},
        {480, 512, 128, "up3"}, {1920, 32, 192, "r3a"}, {1920, 64, 32, "r3b"}};
    for (auto &g : gs) {
        std::vector<float> w((size_t)g.N * g.K), a((size_t)g.M * g.K), c((size_t)g.M * g.N);
        for (auto &v : w) v = nd(r);
        for (auto &v : a) v = nd(r);
        PackedF32 p; p.pack(w.data(), g.N, g.K);
        for (int th : {1, 4}) {
            double best = 1e9;
            for (int rep = 0; rep < 20; rep++) { auto t0 = std::chrono::steady_clock::now(); sgemm(a.data(), g.M, p, nullptr, c.data(), &pool, th); best = std::min(best, ms(t0)); }
            printf("sgemm %-10s M=%4d N=%4d K=%4d threads %d: %.3f ms  %.1f GFLOP/s\n", g.n, g.M, g.N, g.K, th, best, 2.0 * g.M * g.N * g.K / best / 1e6);
        }
    }
}
