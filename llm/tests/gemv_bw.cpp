// GEMV bandwidth microbenchmark over about 640 MB of Q4 matrices (60 x 10.6 MB, defeats caches).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../src/kernels.h"
#include "../src/threadpool.h"
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gemv_bw THREADS\n"); return 2; }
    int nth = atoi(argv[1]);
    const int N = 12288, K = 1536, NM = 60;  // 60 x 10.6 MB
    std::vector<g4::Q4Mat> mats(NM);
    std::vector<uint8_t> src((size_t)N * K / 32 * 18);
    for (size_t i = 0; i < src.size(); i++) src[i] = rand();
    for (auto &m : mats) g4::repack_q4_0(src.data(), N, K, m);
    std::vector<int8_t> q(K); std::vector<float> d(K / 32), d8(K / 32); for (auto &v : q) v = rand() % 50; for (auto &v : d) v = 0.01f;
    g4::ActQ a{q.data(), d.data(), d8.data(), nullptr};
    std::vector<float> y(N);
    g4::ThreadPool pool(4);
    double best = 1e9;
    for (int r = 0; r < 5; r++) {
        double t0 = ms();
        pool.run(nth, [&](int tid, int n) {
            for (auto &m : mats) { int G = N / 4, a0 = G * tid / n, b0 = G * (tid + 1) / n; g4::gemv_q4(m, a, y.data(), a0, b0); pool.barrier(); }
        });
        best = std::min(best, ms() - t0);
    }
    double bytes = (double)NM * mats[0].group_bytes() * (N / 4);
    printf("threads %d: %.2f GB/s\n", nth, bytes / best / 1e6);
}
