// GEMM (M tokens) throughput over ~640 MB of Q4 matrices: time vs pure streaming.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../src/kernels.h"
#include "../src/threadpool.h"
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gemm_bw THREADS\n"); return 2; }
    int nth = atoi(argv[1]);
    const int N = 12288, K = 1536, NM = 60;
    std::vector<g4::Q4Mat> mats(NM);
    std::vector<uint8_t> src((size_t)N * K / 32 * 18);
    for (size_t i = 0; i < src.size(); i++) src[i] = rand();
    for (auto &m : mats) g4::repack_q4_0(src.data(), N, K, m);
    std::vector<int8_t> q(8 * K); std::vector<float> d(8 * K / 32), d8(8 * K / 32);
    for (auto &v : q) v = rand() % 50;
    for (auto &v : d) v = 0.01f;
    std::vector<g4::ActQ> a(8);
    for (int t = 0; t < 8; t++) a[t] = g4::ActQ{q.data() + t * K, d.data() + t * K / 32, d8.data() + t * K / 32, nullptr};
    std::vector<float> y(8 * N);
    g4::ThreadPool pool(4);
    double bytes = (double)NM * mats[0].group_bytes() * (N / 4);
    for (int M = 1; M <= 8; M *= 2) {
        double best = 1e9;
        for (int r = 0; r < 4; r++) {
            double t0 = ms();
            pool.run(nth, [&](int tid, int n) {
                for (auto &m : mats) { int G = N / 4, a0 = G * tid / n, b0 = G * (tid + 1) / n;
                    if (M == 1) g4::gemv_q4(m, a[0], y.data(), a0, b0); else g4::gemm_q4(m, a.data(), M, y.data(), N, a0, b0); pool.barrier(); }
            });
            best = std::min(best, ms() - t0);
        }
        printf("threads %d M=%d: %.1f ms  %.2f GB/s  (%.1f GMAC/s)\n", nth, M, best, bytes / best / 1e6, (double)NM * N * K * M / best / 1e6);
    }
}
