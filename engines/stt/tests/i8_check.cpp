// gemm_i8 against a scalar reference of the same quantization (must agree to float rounding)
// and against f32 (the quantization error); then its speed for encoder-like shapes.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "pk/kernels.h"
#include "common/threadpool.h"

using namespace stt;

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 4;
    const bool check = argc > 2 && argv[2][0] == 'c';   // also the slow scalar reference
    common::ThreadPool pool(nth, 0);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0, 1);
    for (int KB : {0, 256, 128}) {
        for (auto sh : std::vector<std::array<int, 3>>{{50, 1024, 4096}, {13, 4096, 1024}, {50, 2048, 1024}, {3, 1024, 1024}}) {
            const int M = sh[0], N = sh[1], K = sh[2];
            std::vector<float> W((size_t)N * K), x((size_t)M * K), bias(N), ref((size_t)M * N), C((size_t)M * N), Cf((size_t)M * N);
            for (auto &v : W) v = nd(rng) * 0.03f;
            for (auto &v : x) v = nd(rng);
            for (auto &v : bias) v = nd(rng);
            I8Mat q; q.quantize(W.data(), N, K, KB);
            I8Act a; a.quantize(x.data(), M, K, KB);
            gemm_i8(a, q, bias.data(), C.data(), &pool, nth);
            // scalar reference from the stored quantized values
            const int kb = q.KB, nkb = K / kb;
            double maxd = 0, e2 = 0, r2 = 0;
            for (int m = 0; m < (check ? M : 0); m++)
                for (int n = 0; n < N; n++) {
                    double s = bias[n], sf = bias[n];
                    for (int b = 0; b < nkb; b++) {
                        long acc = 0;
                        for (int i = 0; i < kb; i++) {
                            int k = b * kb + i;
                            int wv = q.w[(((size_t)(n / 8) * (K / 4) + k / 4) * 2 + (n % 8) / 4) * 16 + (n % 4) * 4 + k % 4];
                            int av = a.a[(((size_t)(m / 8) * (K / 4) + k / 4) * 2 + (m % 8) / 4) * 16 + (m % 4) * 4 + k % 4];
                            acc += wv * av;
                        }
                        s += (double)acc * q.s[(size_t)b * N + n] * a.s[(size_t)b * a.Mp + m];
                    }
                    for (int k = 0; k < K; k++) sf += (double)x[(size_t)m * K + k] * W[(size_t)n * K + k];
                    maxd = std::max(maxd, std::fabs(s - C[(size_t)m * N + n]) / (std::fabs(s) + 1));
                    e2 += (C[(size_t)m * N + n] - sf) * (C[(size_t)m * N + n] - sf); r2 += (sf - bias[n]) * (sf - bias[n]);
                }
            // speed
            int reps = 20;
            double t0 = now_ms();
            for (int r = 0; r < reps; r++) { a.quantize(x.data(), M, K, KB); gemm_i8(a, q, bias.data(), C.data(), &pool, nth); }
            double ms = (now_ms() - t0) / reps;
            PackedF32 pf; pf.pack(W.data(), N, K);
            t0 = now_ms();
            for (int r = 0; r < reps; r++) sgemm(x.data(), M, pf, bias.data(), Cf.data(), &pool, nth);
            double msf = (now_ms() - t0) / reps;
            printf("KB %4d  M %3d N %4d K %4d: vs scalar %.1e, rel err vs f32 %.2e | i8 %.3f ms (%.0f GMAC/s)  f32 %.3f ms (%.0f GMAC/s)\n", q.KB, M, N, K, maxd,
                   std::sqrt(e2 / r2), ms, (double)M * N * K / ms / 1e6, msf, (double)M * N * K / msf / 1e6);
        }
    }
}
