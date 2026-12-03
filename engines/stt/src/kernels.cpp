#include "pk/kernels.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common/threadpool.h"

namespace stt {

// ---------------------------------------------------------------- packed f32 GEMM

void PackedF32::pack(const float *W, int n, int k) {
    if (k % 4) throw std::runtime_error("sgemm: K must be a multiple of 4");
    N = n; K = k;
    int np = (n + 15) / 16;
    p.assign((size_t)np * k * 16, 0.f);
    for (int o = 0; o < n; o++)
        for (int i = 0; i < k; i++) p[((size_t)(o / 16) * k + i) * 16 + (o % 16)] = W[(size_t)o * k + i];
}

// MR rows of A x 16 columns of panel P.
template <int MR>
static inline void kern(const float *A, int lda, const float *P, int K, const float *bias, float *C, int ldc, int ncols) {
    float32x4_t c[MR][4];
    for (int r = 0; r < MR; r++)
        for (int j = 0; j < 4; j++) c[r][j] = vdupq_n_f32(0);
    for (int k = 0; k < K; k += 4) {
        float32x4_t a[MR];
        for (int r = 0; r < MR; r++) a[r] = vld1q_f32(A + (size_t)r * lda + k);
        const float *b = P + (size_t)k * 16;
#define STEP(kk)                                                                            \
        {                                                                                   \
            float32x4_t b0 = vld1q_f32(b + kk * 16), b1 = vld1q_f32(b + kk * 16 + 4);        \
            float32x4_t b2 = vld1q_f32(b + kk * 16 + 8), b3 = vld1q_f32(b + kk * 16 + 12);   \
            for (int r = 0; r < MR; r++) {                                                  \
                c[r][0] = vfmaq_laneq_f32(c[r][0], b0, a[r], kk);                           \
                c[r][1] = vfmaq_laneq_f32(c[r][1], b1, a[r], kk);                           \
                c[r][2] = vfmaq_laneq_f32(c[r][2], b2, a[r], kk);                           \
                c[r][3] = vfmaq_laneq_f32(c[r][3], b3, a[r], kk);                           \
            }                                                                               \
        }
        STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
    }
    for (int r = 0; r < MR; r++) {
        float out[16];
        for (int j = 0; j < 4; j++) {
            float32x4_t v = c[r][j];
            if (bias) v = vaddq_f32(v, vld1q_f32(bias + j * 4));
            vst1q_f32(out + j * 4, v);
        }
        memcpy(C + (size_t)r * ldc, out, ncols * 4);
    }
}

void sgemm(const float *A, int M, const PackedF32 &W, const float *bias, float *C, common::ThreadPool *pool, int nth) {
    const int K = W.K, N = W.N, np = (N + 15) / 16;
    const int lda = K;
    // padded bias so a panel can always read 16 values
    std::vector<float> bpad;
    if (bias) { bpad.assign((size_t)np * 16, 0.f); memcpy(bpad.data(), bias, N * 4); }
    const float *bp = bias ? bpad.data() : nullptr;
    auto work = [&](int m0, int m1, int p0, int p1) {
        for (int pi = p0; pi < p1; pi++) {
            const float *P = W.p.data() + (size_t)pi * K * 16;
            int ncols = std::min(16, N - pi * 16);
            const float *bb = bp ? bp + pi * 16 : nullptr;
            int m = m0;
            for (; m + 4 <= m1; m += 4) kern<4>(A + (size_t)m * lda, lda, P, K, bb, C + (size_t)m * N + pi * 16, N, ncols);
            switch (m1 - m) {
                case 3: kern<3>(A + (size_t)m * lda, lda, P, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                case 2: kern<2>(A + (size_t)m * lda, lda, P, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                case 1: kern<1>(A + (size_t)m * lda, lda, P, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                default: break;
            }
        }
    };
    if (!pool || nth <= 1) { work(0, M, 0, np); return; }
    const bool by_rows = np < 2 * nth && M >= 8 * nth;
    pool->run(nth, [&](int tid, int n) {
        int a, b;
        if (by_rows) { common::ThreadPool::split(M, tid, n, 4, a, b); work(a, b, 0, np); }
        else { common::ThreadPool::split(np, tid, n, 1, a, b); work(0, M, a, b); }
    });
}

template <int MR>
static inline void kern_np(const float *A, int lda, const float *B, int ldb, int K, float *C, int ldc, bool zpad) {
    float32x4_t c[MR][4];
    for (int r = 0; r < MR; r++)
        for (int j = 0; j < 4; j++) c[r][j] = vdupq_n_f32(0);
    int k = 0;
    for (; k + 4 <= K; k += 4) {
        float32x4_t a[MR];
        for (int r = 0; r < MR; r++) a[r] = vld1q_f32(A + (size_t)r * lda + k);
#define STEPN(kk)                                                                           \
        {                                                                                   \
            const float *b = B + (size_t)(k + kk) * ldb;                                    \
            float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4);                            \
            float32x4_t b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);                       \
            for (int r = 0; r < MR; r++) {                                                  \
                c[r][0] = vfmaq_laneq_f32(c[r][0], b0, a[r], kk);                           \
                c[r][1] = vfmaq_laneq_f32(c[r][1], b1, a[r], kk);                           \
                c[r][2] = vfmaq_laneq_f32(c[r][2], b2, a[r], kk);                           \
                c[r][3] = vfmaq_laneq_f32(c[r][3], b3, a[r], kk);                           \
            }                                                                               \
        }
        STEPN(0) STEPN(1) STEPN(2) STEPN(3)
#undef STEPN
    }
    for (; k < K; k++) {
        const float *b = B + (size_t)k * ldb;
        float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);
        for (int r = 0; r < MR; r++) {
            const float av = A[(size_t)r * lda + k];
            c[r][0] = vfmaq_n_f32(c[r][0], b0, av);
            c[r][1] = vfmaq_n_f32(c[r][1], b1, av);
            c[r][2] = vfmaq_n_f32(c[r][2], b2, av);
            c[r][3] = vfmaq_n_f32(c[r][3], b3, av);
        }
    }
    const float32x4_t z = vdupq_n_f32(0);
    for (int r = 0; r < MR; r++)
        for (int j = 0; j < 4; j++) vst1q_f32(C + (size_t)r * ldc + j * 4, zpad ? vaddq_f32(c[r][j], z) : c[r][j]);
}

void sgemm_nopack(const float *A, int lda, int M, const float *B, int ldb, int N, int K, float *C, int ldc, bool zpad) {
    if (N % 16) throw std::runtime_error("sgemm_nopack: N must be a multiple of 16");
    for (int j = 0; j < N; j += 16) {
        int m = 0;
        for (; m + 4 <= M; m += 4) kern_np<4>(A + (size_t)m * lda, lda, B + j, ldb, K, C + (size_t)m * ldc + j, ldc, zpad);
        switch (M - m) {
            case 3: kern_np<3>(A + (size_t)m * lda, lda, B + j, ldb, K, C + (size_t)m * ldc + j, ldc, zpad); break;
            case 2: kern_np<2>(A + (size_t)m * lda, lda, B + j, ldb, K, C + (size_t)m * ldc + j, ldc, zpad); break;
            case 1: kern_np<1>(A + (size_t)m * lda, lda, B + j, ldb, K, C + (size_t)m * ldc + j, ldc, zpad); break;
            default: break;
        }
    }
}

// ---------------------------------------------------------------- packed f16-weight GEMM

void PackedF16::pack(const float *W, int n, int k) {
    if (k % 4) throw std::runtime_error("sgemm_f16: K must be a multiple of 4");
    N = n; K = k;
    int np = (n + 15) / 16;
    p.assign((size_t)np * k * 16, (_Float16)0.f);
    for (int o = 0; o < n; o++)
        for (int i = 0; i < k; i++) p[((size_t)(o / 16) * k + i) * 16 + (o % 16)] = (_Float16)W[(size_t)o * k + i];
}

template <int MR>
static inline void kern16(const float *A, int lda, const float16_t *P, int K, const float *bias, float *C, int ldc, int ncols) {
    float32x4_t c[MR][4];
    for (int r = 0; r < MR; r++)
        for (int j = 0; j < 4; j++) c[r][j] = vdupq_n_f32(0);
    for (int k = 0; k < K; k += 4) {
        float32x4_t a[MR];
        for (int r = 0; r < MR; r++) a[r] = vld1q_f32(A + (size_t)r * lda + k);
        const float16_t *b = P + (size_t)k * 16;
#define STEP16(kk)                                                                          \
        {                                                                                   \
            float16x8_t h0 = vld1q_f16(b + kk * 16), h1 = vld1q_f16(b + kk * 16 + 8);        \
            float32x4_t b0 = vcvt_f32_f16(vget_low_f16(h0)), b1 = vcvt_high_f32_f16(h0);     \
            float32x4_t b2 = vcvt_f32_f16(vget_low_f16(h1)), b3 = vcvt_high_f32_f16(h1);     \
            for (int r = 0; r < MR; r++) {                                                  \
                c[r][0] = vfmaq_laneq_f32(c[r][0], b0, a[r], kk);                           \
                c[r][1] = vfmaq_laneq_f32(c[r][1], b1, a[r], kk);                           \
                c[r][2] = vfmaq_laneq_f32(c[r][2], b2, a[r], kk);                           \
                c[r][3] = vfmaq_laneq_f32(c[r][3], b3, a[r], kk);                           \
            }                                                                               \
        }
        STEP16(0) STEP16(1) STEP16(2) STEP16(3)
#undef STEP16
    }
    for (int r = 0; r < MR; r++) {
        float out[16];
        for (int j = 0; j < 4; j++) {
            float32x4_t v = c[r][j];
            if (bias) v = vaddq_f32(v, vld1q_f32(bias + j * 4));
            vst1q_f32(out + j * 4, v);
        }
        memcpy(C + (size_t)r * ldc, out, ncols * 4);
    }
}

void sgemm_f16(const float *A, int M, const PackedF16 &W, const float *bias, float *C, common::ThreadPool *pool, int nth) {
    const int K = W.K, N = W.N, np = (N + 15) / 16;
    const int lda = K;
    std::vector<float> bpad;
    if (bias) { bpad.assign((size_t)np * 16, 0.f); memcpy(bpad.data(), bias, N * 4); }
    const float *bp = bias ? bpad.data() : nullptr;
    auto work = [&](int m0, int m1, int p0, int p1) {
        for (int pi = p0; pi < p1; pi++) {
            const float16_t *P = (const float16_t *)W.p.data() + (size_t)pi * K * 16;
            int ncols = std::min(16, N - pi * 16);
            const float *bb = bp ? bp + pi * 16 : nullptr;
            int m = m0;
            for (; m + 4 <= m1; m += 4) kern16<4>(A + (size_t)m * lda, lda, P, K, bb, C + (size_t)m * N + pi * 16, N, ncols);
            switch (m1 - m) {
                case 3: kern16<3>(A + (size_t)m * lda, lda, P, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                case 2: kern16<2>(A + (size_t)m * lda, lda, P, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                case 1: kern16<1>(A + (size_t)m * lda, lda, P, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                default: break;
            }
        }
    };
    if (!pool || nth <= 1) { work(0, M, 0, np); return; }
    const bool by_rows = np < 2 * nth && M >= 8 * nth;
    pool->run(nth, [&](int tid, int n) {
        int a, b;
        if (by_rows) { common::ThreadPool::split(M, tid, n, 4, a, b); work(a, b, 0, np); }
        else { common::ThreadPool::split(np, tid, n, 1, a, b); work(0, M, a, b); }
    });
}

// ---------------------------------------------------------------- elementwise math

static inline float32x4_t exp_ps(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.3f));
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    // x - fx*ln2 in two parts (cephes)
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    float32x4_t r2 = vmulq_f32(r, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), p, r2);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

// x / (1 + exp(-x)) on 4 values: silu_inplace and the int8 GEMM's SiLU output (the same operations)
static inline float32x4_t silu_ps(float32x4_t v) { return vdivq_f32(v, vaddq_f32(vdupq_n_f32(1.f), exp_ps(vnegq_f32(v)))); }

void silu_inplace(float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, silu_ps(vld1q_f32(x + i)));
    for (; i < n; i++) x[i] = x[i] / (1.f + std::exp(-x[i]));
}

void sigmoid_inplace(float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        vst1q_f32(x + i, vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(vdupq_n_f32(1.f), exp_ps(vnegq_f32(v)))));
    }
    for (; i < n; i++) x[i] = 1.f / (1.f + std::exp(-x[i]));
}

float exp_sub_sum(float *x, size_t n, float mx) {
    size_t i = 0;
    const float32x4_t m = vdupq_n_f32(mx);
    float32x4_t acc = vdupq_n_f32(0);
    for (; i + 4 <= n; i += 4) {
        float32x4_t e = exp_ps(vsubq_f32(vld1q_f32(x + i), m));
        vst1q_f32(x + i, e); acc = vaddq_f32(acc, e);
    }
    float s = vaddvq_f32(acc);
    for (; i < n; i++) { x[i] = std::exp(x[i] - mx); s += x[i]; }
    return s;
}

// ---------------------------------------------------------------- Q8_0

static inline float f16_round(float v) { return (float)(_Float16)v; }

void Q8Mat::quantize(const float *W, int n, int k) {
    if (k % 32 || n % 4) throw std::runtime_error("q8: K must be a multiple of 32 and N of 4");
    N = n; K = k;
    const int nb = k / 32;
    g.assign((size_t)(n / 4) * nb * 144, 0);
    for (int o = 0; o < n; o++)
        for (int b = 0; b < nb; b++) {
            const float *s = W + (size_t)o * k + b * 32;
            float amax = 0; for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(s[i]));
            float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
            uint8_t *blk = &g[((size_t)(o / 4) * nb + b) * 144];
            float df = f16_round(dd);
            memcpy(blk + (o % 4) * 4, &df, 4);
            for (int i = 0; i < 32; i++) {
                int8_t q = (int8_t)std::lround(s[i] * id);
                blk[16 + (i / 4) * 16 + (o % 4) * 4 + (i % 4)] = (uint8_t)q;
            }
        }
}

void Q8Act::quantize(const float *x, int m, int k) {
    M = m; K = k;
    q.resize((size_t)m * k); d.resize((size_t)m * (k / 32));
    for (int r = 0; r < m; r++)
        for (int b = 0; b < k / 32; b++) {
            const float *s = x + (size_t)r * k + b * 32;
            float32x4_t mx = vdupq_n_f32(0);
            for (int i = 0; i < 32; i += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(s + i)));
            float amax = vmaxvq_f32(mx);
            float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
            int8_t *qq = &q[(size_t)r * k + b * 32];
            for (int i = 0; i < 32; i++) qq[i] = (int8_t)std::lround(s[i] * id);
            d[(size_t)r * (k / 32) + b] = f16_round(dd);
        }
}

// One group of 4 weight rows x MT tokens.
template <int MT>
static inline void q8_tile(const uint8_t *grp, int nb, const Q8Act &A, int m0, float *C, int N, int o) {
    float32x4_t acc[MT];
    for (int t = 0; t < MT; t++) acc[t] = vdupq_n_f32(0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = grp + (size_t)b * 144;
        const float32x4_t wd = vld1q_f32((const float *)blk);
        const int8x16_t w0 = vld1q_s8((const int8_t *)blk + 16), w1 = vld1q_s8((const int8_t *)blk + 32),
                        w2 = vld1q_s8((const int8_t *)blk + 48), w3 = vld1q_s8((const int8_t *)blk + 64),
                        w4 = vld1q_s8((const int8_t *)blk + 80), w5 = vld1q_s8((const int8_t *)blk + 96),
                        w6 = vld1q_s8((const int8_t *)blk + 112), w7 = vld1q_s8((const int8_t *)blk + 128);
        for (int t = 0; t < MT; t++) {
            const int8_t *aq = A.q.data() + (size_t)(m0 + t) * A.K + b * 32;
            const int8x16_t a0 = vld1q_s8(aq), a1 = vld1q_s8(aq + 16);
            int32x4_t i = vdotq_laneq_s32(vdupq_n_s32(0), w0, a0, 0);
            i = vdotq_laneq_s32(i, w1, a0, 1);
            i = vdotq_laneq_s32(i, w2, a0, 2);
            i = vdotq_laneq_s32(i, w3, a0, 3);
            i = vdotq_laneq_s32(i, w4, a1, 0);
            i = vdotq_laneq_s32(i, w5, a1, 1);
            i = vdotq_laneq_s32(i, w6, a1, 2);
            i = vdotq_laneq_s32(i, w7, a1, 3);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(i), vmulq_n_f32(wd, A.d[(size_t)(m0 + t) * (A.K / 32) + b]));
        }
    }
    for (int t = 0; t < MT; t++) vst1q_f32(C + (size_t)(m0 + t) * N + o, acc[t]);
}

void gemm_q8(const Q8Act &A, const Q8Mat &W, float *C, common::ThreadPool *pool, int nth) {
    if (A.K != W.K) throw std::runtime_error("gemm_q8: K mismatch");
    const int K = W.K, N = W.N, M = A.M, nb = K / 32;
    auto work = [&](int o0, int o1) {
        for (int o = o0; o < o1; o += 4) {
            const uint8_t *grp = W.g.data() + (size_t)(o / 4) * nb * 144;
            int m = 0;
            for (; m + 4 <= M; m += 4) q8_tile<4>(grp, nb, A, m, C, N, o);
            switch (M - m) {
                case 3: q8_tile<3>(grp, nb, A, m, C, N, o); break;
                case 2: q8_tile<2>(grp, nb, A, m, C, N, o); break;
                case 1: q8_tile<1>(grp, nb, A, m, C, N, o); break;
                default: break;
            }
        }
    };
    if (!pool || nth <= 1) { work(0, N); return; }
    pool->run(nth, [&](int tid, int n) { int a, b; common::ThreadPool::split(N, tid, n, 4, a, b); work(a, b); });
}

}  // namespace stt

// ---------------------------------------------------------------- int8, large scale blocks

namespace stt {

void I8Mat::quantize(const float *W, int n, int k, int kb) {
    if (kb <= 0) kb = k;
    if (n % 8 || k % 4 || kb % 4 || k % kb) throw std::runtime_error("i8: N must be a multiple of 8, K of 4, and KB must divide K");
    N = n; K = k; KB = kb;
    const int nkb = k / kb;
    w.assign((size_t)n * k, 0);
    s.assign((size_t)nkb * n, 0.f);
    for (int o = 0; o < n; o++)
        for (int b = 0; b < nkb; b++) {
            const float *src = W + (size_t)o * k + (size_t)b * kb;
            float amax = 0;
            for (int i = 0; i < kb; i++) amax = std::max(amax, std::fabs(src[i]));
            const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
            s[(size_t)b * n + o] = d;
            for (int i = 0; i < kb; i++) {
                const int kk = b * kb + i;
                int q = (int)std::nearbyint(src[i] * id);
                q = std::max(-127, std::min(127, q));
                w[(((size_t)(o / 8) * (k / 4) + kk / 4) * 2 + (o % 8) / 4) * 16 + (o % 4) * 4 + kk % 4] = (int8_t)q;
            }
        }
}

void I8Act::prepare(int m, int k, int kb) {
    if (kb <= 0) kb = k;
    if (k % kb || kb % 4) throw std::runtime_error("i8 activations: KB must divide K and be a multiple of 4");
    M = m; K = k; KB = kb; Mp = (m + 7) / 8 * 8;
    const int nkb = k / kb;
    a.resize((size_t)Mp * k);
    s.resize((size_t)nkb * Mp);
    for (int r = m; r < Mp; r++) {
        int8_t *base = &a[((size_t)(r / 8) * (k / 4) * 2 + (r % 8) / 4) * 16 + (r % 4) * 4];
        for (int kk = 0; kk < k; kk += 4) memset(base + (size_t)(kk / 4) * 32, 0, 4);
        for (int b = 0; b < nkb; b++) s[(size_t)b * Mp + r] = 0.f;
    }
}

void I8Act::quantize_row(const float *row, int r) {
    const int k = K, kb = KB, nkb = k / kb;
    int8_t *base = &a[((size_t)(r / 8) * (k / 4) * 2 + (r % 8) / 4) * 16 + (r % 4) * 4];
    for (int b = 0; b < nkb; b++) {
        const float *src = row + (size_t)b * kb;
        float32x4_t mx = vdupq_n_f32(0);
        for (int i = 0; i < kb; i += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(src + i)));
        const float amax = vmaxvq_f32(mx), d = amax / 127.f, id = d ? 1.f / d : 0.f;
        s[(size_t)b * Mp + r] = d;
        const float32x4_t vid = vdupq_n_f32(id);
        for (int i = 0; i < kb; i += 4) {
            int32x4_t q = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i), vid));
            int16x4_t q16 = vqmovn_s32(q);
            int8x8_t q8 = vqmovn_s16(vcombine_s16(q16, q16));
            const int kk = b * kb + i;
            vst1_lane_s32((int32_t *)(base + (size_t)(kk / 4) * 32), vreinterpret_s32_s8(q8), 0);
        }
    }
}

void I8Act::quantize(const float *x, int m, int k, int kb, common::ThreadPool *pool, int nth) {
    prepare(m, k, kb);
    auto rows = [&](int r0, int r1) { for (int r = r0; r < r1; r++) quantize_row(x + (size_t)r * K, r); };
    if (!pool || nth <= 1 || m < 8) { rows(0, m); return; }
    pool->run(nth, [&](int tid, int n) { int r0, r1; common::ThreadPool::split(m, tid, n, 1, r0, r1); if (r0 < r1) rows(r0, r1); });
}

// One tile: 8 columns (panel p) x NT tokens of group g (NT = 1..8: the last group computes only its
// real tokens). Each output is summed in the same order whatever NT is, so the tile size does not
// change a bit.
template <int NT, bool SILU>
static inline void i8_tile(const I8Act &A, const I8Mat &W, const float *bias, float *C, int p, int g) {
    const int K = W.K, N = W.N, KB = W.KB, nkb = K / KB;
    float32x4_t out[NT][2];
    for (int t = 0; t < NT; t++) out[t][0] = out[t][1] = vdupq_n_f32(0);
    const int8_t *wp = W.w.data() + (size_t)p * (K / 4) * 32;
    const int8_t *ap = A.a.data() + (size_t)g * (K / 4) * 32;
    for (int b = 0; b < nkb; b++) {
        int32x4_t c0[NT], c1[NT];
        for (int t = 0; t < NT; t++) c0[t] = c1[t] = vdupq_n_s32(0);
        const int8_t *wq = wp + (size_t)b * (KB / 4) * 32, *aq = ap + (size_t)b * (KB / 4) * 32;
#pragma GCC unroll 4   // 1 to 2 % faster (decision 0017)
        for (int st = 0; st < KB / 4; st++, wq += 32, aq += 32) {
            const int8x16_t w0 = vld1q_s8(wq), w1 = vld1q_s8(wq + 16);
            const int8x16_t a0 = vld1q_s8(aq);
#define I8_ROW(t, av, lane)                                                            \
            if constexpr (NT > t) {                                                    \
                c0[t] = vdotq_laneq_s32(c0[t], w0, av, lane);                          \
                c1[t] = vdotq_laneq_s32(c1[t], w1, av, lane);                          \
            }
            I8_ROW(0, a0, 0) I8_ROW(1, a0, 1) I8_ROW(2, a0, 2) I8_ROW(3, a0, 3)
            if constexpr (NT > 4) {
                const int8x16_t a1 = vld1q_s8(aq + 16);
                I8_ROW(4, a1, 0) I8_ROW(5, a1, 1) I8_ROW(6, a1, 2) I8_ROW(7, a1, 3)
            }
#undef I8_ROW
        }
        const float32x4_t ws0 = vld1q_f32(&W.s[(size_t)b * N + p * 8]), ws1 = vld1q_f32(&W.s[(size_t)b * N + p * 8 + 4]);
        const float *as = &A.s[(size_t)b * A.Mp + g * 8];
        for (int t = 0; t < NT; t++) {
            out[t][0] = vfmaq_f32(out[t][0], vcvtq_f32_s32(c0[t]), vmulq_n_f32(ws0, as[t]));
            out[t][1] = vfmaq_f32(out[t][1], vcvtq_f32_s32(c1[t]), vmulq_n_f32(ws1, as[t]));
        }
    }
    float32x4_t b0 = vdupq_n_f32(0), b1 = b0;
    if (bias) { b0 = vld1q_f32(bias + p * 8); b1 = vld1q_f32(bias + p * 8 + 4); }
    for (int t = 0; t < NT; t++) {
        float *c = C + (size_t)(g * 8 + t) * N + p * 8;
        float32x4_t y0 = vaddq_f32(out[t][0], b0), y1 = vaddq_f32(out[t][1], b1);
        if constexpr (SILU) { y0 = silu_ps(y0); y1 = silu_ps(y1); }
        vst1q_f32(c, y0);
        vst1q_f32(c + 4, y1);
    }
}

template <bool SILU>
static void gemm_i8_(const I8Act &A, const I8Mat &W, const float *bias, float *C, common::ThreadPool *pool, int nth) {
    if (A.K != W.K || A.KB != W.KB) throw std::runtime_error("gemm_i8: K or block mismatch");
    const int np = W.N / 8, ng = A.Mp / 8, last = A.M - (ng - 1) * 8;   // tokens in the last group: 1..8
    if (ng == 0) return;
    auto tile = [&](int p, int g) {
        if (g < ng - 1) { i8_tile<8, SILU>(A, W, bias, C, p, g); return; }
        switch (last) {
            case 1: i8_tile<1, SILU>(A, W, bias, C, p, g); break;
            case 2: i8_tile<2, SILU>(A, W, bias, C, p, g); break;
            case 3: i8_tile<3, SILU>(A, W, bias, C, p, g); break;
            case 4: i8_tile<4, SILU>(A, W, bias, C, p, g); break;
            case 5: i8_tile<5, SILU>(A, W, bias, C, p, g); break;
            case 6: i8_tile<6, SILU>(A, W, bias, C, p, g); break;
            case 7: i8_tile<7, SILU>(A, W, bias, C, p, g); break;
            default: i8_tile<8, SILU>(A, W, bias, C, p, g); break;
        }
    };
    if (!pool || nth <= 1) { for (int p = 0; p < np; p++) for (int g = 0; g < ng; g++) tile(p, g); return; }
    // The threads go through the panels together (decision 0014): tile g of panel p goes to thread
    // (p (ng + sh) + g) mod nth, with the smallest sh >= 0 for which ng + sh and nth are coprime, so
    // every thread computes each token group once in nth panels (the short last group in turn), and
    // all threads read the same few neighbouring panels at a time instead of nth separate ranges of
    // the weights (7 to 25 % faster with the weights streamed from memory). A tile computes the same
    // sums whatever thread runs it.
    auto gcd = [](int a, int b) { while (b) { const int t = a % b; a = b; b = t; } return a; };
    pool->run(nth, [&](int tid, int n) {
        int sh = 0;
        while (gcd(ng + sh, n) != 1) sh++;
        const int step = (ng + sh) % n;
        for (int p = 0, r = 0; p < np; p++, r = (r + step) % n)   // r = p (ng + sh) mod n
            for (int g = 0; g < ng; g++)
                if ((r + g) % n == tid) tile(p, g);
    });
}

void gemm_i8(const I8Act &A, const I8Mat &W, const float *bias, float *C, common::ThreadPool *pool, int nth, bool silu) {
    if (silu) gemm_i8_<true>(A, W, bias, C, pool, nth); else gemm_i8_<false>(A, W, bias, C, pool, nth);
}

}  // namespace stt
