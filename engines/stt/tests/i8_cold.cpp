// gemm_i8 with weights hot in cache vs. streamed from DRAM (cycling through 48 FF-sized matrices).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "pk/kernels.h"
#include "common/threadpool.h"
using namespace stt;
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    const int nth = 4, M = argc > 1 ? atoi(argv[1]) : 50, N = 4096, K = 1024, NM = 48;
    common::ThreadPool pool(nth, 0);
    std::mt19937 rng(1); std::normal_distribution<float> nd(0, 1);
    std::vector<float> W((size_t)N * K), x((size_t)M * K), C((size_t)M * N);
    for (auto &v : W) v = nd(rng);
    for (auto &v : x) v = nd(rng);
    std::vector<I8Mat> mats(NM);
    for (auto &m : mats) m.quantize(W.data(), N, K, 256);
    I8Act a; a.quantize(x.data(), M, K, 256);
    for (int rep = 0; rep < 2; rep++) {
        double t0 = now_ms();
        for (int r = 0; r < NM; r++) gemm_i8(a, mats[0], nullptr, C.data(), &pool, nth);
        double hot = (now_ms() - t0) / NM;
        t0 = now_ms();
        for (int r = 0; r < NM; r++) gemm_i8(a, mats[r], nullptr, C.data(), &pool, nth);
        double cold = (now_ms() - t0) / NM;
        printf("M %d: hot %.3f ms (%.0f GMAC/s), cold %.3f ms (%.0f GMAC/s, %.1f GB/s weights)\n", M, hot, (double)M * N * K / hot / 1e6, cold,
               (double)M * N * K / cold / 1e6, (double)N * K / cold / 1e6);
    }
}
