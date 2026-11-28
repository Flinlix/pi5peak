#include "kernels.h"

#include <arm_neon.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "threadpool.h"

namespace p40 {

// ---------------------------------------------------------------- packed f32 GEMM

void PackedF32::pack(const float *W, int n, int k) {
    if (k % 4) throw std::runtime_error("sgemm: K must be a multiple of 4");
    N = n; K = k;
    int np = (n + 15) / 16;
    p.assign((size_t)np * k * 16, 0.f);
    for (int o = 0; o < n; o++)
        for (int i = 0; i < k; i++) p[((size_t)(o / 16) * k + i) * 16 + (o % 16)] = W[(size_t)o * k + i];
}

void PackedF32::to_bf16() {
    pb.resize(p.size());
    for (size_t i = 0; i < p.size(); i++) {
        uint32_t u; memcpy(&u, &p[i], 4);
        pb[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // round to nearest even (no NaN here)
    }
    std::vector<float>().swap(p);
}

// MR rows of A x 16 columns of panel P, k in [k0, k1). ACC: C is MR rows of 16 partial sums (row
// stride 16), read before and written after (a K range of a longer sum); else the sums start at
// 0 and C gets them plus the bias, ncols columns. Every output's FMAs run in k order either way.
template <int MR, bool ACC = false>
static inline void kern(const float *A, int lda, const float *P, int k0, int k1, const float *bias, float *C, int ldc, int ncols) {
    float32x4_t c[MR][4];
    for (int r = 0; r < MR; r++)
        for (int j = 0; j < 4; j++) c[r][j] = ACC ? vld1q_f32(C + r * 16 + j * 4) : vdupq_n_f32(0);
    for (int k = k0; k < k1; k += 4) {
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
    if (ACC) {
        for (int r = 0; r < MR; r++)
            for (int j = 0; j < 4; j++) vst1q_f32(C + r * 16 + j * 4, c[r][j]);
        return;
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

// kern for 6 rows: 24 accumulators, the 6 rows' A (4 k each) and B by two vectors, 32 registers
// in all (an array of accumulators spills here, so they are named).
template <bool ACC>
static inline void kern6(const float *A, int lda, const float *P, int k0, int k1, const float *bias, float *C, int ldc, int ncols) {
#define P40_INIT(r)                                                                                     \
    float32x4_t c##r##0, c##r##1, c##r##2, c##r##3;                                                     \
    if (ACC) {                                                                                          \
        c##r##0 = vld1q_f32(C + r * 16); c##r##1 = vld1q_f32(C + r * 16 + 4);                           \
        c##r##2 = vld1q_f32(C + r * 16 + 8); c##r##3 = vld1q_f32(C + r * 16 + 12);                      \
    } else { c##r##0 = c##r##1 = c##r##2 = c##r##3 = vdupq_n_f32(0); }
    P40_INIT(0) P40_INIT(1) P40_INIT(2) P40_INIT(3) P40_INIT(4) P40_INIT(5)
#undef P40_INIT
    const float *a0p = A, *a1p = A + lda, *a2p = A + 2 * (size_t)lda, *a3p = A + 3 * (size_t)lda, *a4p = A + 4 * (size_t)lda,
                *a5p = A + 5 * (size_t)lda;
    for (int k = k0; k < k1; k += 4) {
        const float32x4_t a0 = vld1q_f32(a0p + k), a1 = vld1q_f32(a1p + k), a2 = vld1q_f32(a2p + k), a3 = vld1q_f32(a3p + k),
                          a4 = vld1q_f32(a4p + k), a5 = vld1q_f32(a5p + k);
        const float *b = P + (size_t)k * 16;
#define P40_HALF(kk, o, x, y)                                                                           \
        {                                                                                               \
            const float32x4_t bx = vld1q_f32(b + kk * 16 + o), by = vld1q_f32(b + kk * 16 + o + 4);    \
            c0##x = vfmaq_laneq_f32(c0##x, bx, a0, kk); c0##y = vfmaq_laneq_f32(c0##y, by, a0, kk);     \
            c1##x = vfmaq_laneq_f32(c1##x, bx, a1, kk); c1##y = vfmaq_laneq_f32(c1##y, by, a1, kk);     \
            c2##x = vfmaq_laneq_f32(c2##x, bx, a2, kk); c2##y = vfmaq_laneq_f32(c2##y, by, a2, kk);     \
            c3##x = vfmaq_laneq_f32(c3##x, bx, a3, kk); c3##y = vfmaq_laneq_f32(c3##y, by, a3, kk);     \
            c4##x = vfmaq_laneq_f32(c4##x, bx, a4, kk); c4##y = vfmaq_laneq_f32(c4##y, by, a4, kk);     \
            c5##x = vfmaq_laneq_f32(c5##x, bx, a5, kk); c5##y = vfmaq_laneq_f32(c5##y, by, a5, kk);     \
        }
        P40_HALF(0, 0, 0, 1) P40_HALF(0, 8, 2, 3) P40_HALF(1, 0, 0, 1) P40_HALF(1, 8, 2, 3)
        P40_HALF(2, 0, 0, 1) P40_HALF(2, 8, 2, 3) P40_HALF(3, 0, 0, 1) P40_HALF(3, 8, 2, 3)
#undef P40_HALF
    }
#define P40_OUT(r)                                                                                      \
    if (ACC) {                                                                                          \
        vst1q_f32(C + r * 16, c##r##0); vst1q_f32(C + r * 16 + 4, c##r##1);                             \
        vst1q_f32(C + r * 16 + 8, c##r##2); vst1q_f32(C + r * 16 + 12, c##r##3);                        \
    } else {                                                                                            \
        float out[16];                                                                                  \
        if (bias) {                                                                                     \
            c##r##0 = vaddq_f32(c##r##0, vld1q_f32(bias)); c##r##1 = vaddq_f32(c##r##1, vld1q_f32(bias + 4)); \
            c##r##2 = vaddq_f32(c##r##2, vld1q_f32(bias + 8)); c##r##3 = vaddq_f32(c##r##3, vld1q_f32(bias + 12)); \
        }                                                                                               \
        vst1q_f32(out, c##r##0); vst1q_f32(out + 4, c##r##1); vst1q_f32(out + 8, c##r##2); vst1q_f32(out + 12, c##r##3); \
        memcpy(C + (size_t)r * ldc, out, ncols * 4);                                                    \
    }
    P40_OUT(0) P40_OUT(1) P40_OUT(2) P40_OUT(3) P40_OUT(4) P40_OUT(5)
#undef P40_OUT
}

// Rows [m0, m1) of one panel: tiles of 4 rows, then the rest; on a K range (ACC, C the
// [m1 - m0][16] partial sums) first tiles of 6 while 10 or more rows remain or exactly 6 (only
// there they are faster; decision 0017). Any tiling gives the same outputs.
template <bool ACC>
static inline void kern_rows(const float *A, int lda, int m0, int m1, const float *P, int k0, int k1, const float *bias, float *C, int ldc,
                             int ncols) {
    auto at = [&](int m) { return ACC ? C + (size_t)(m - m0) * 16 : C + (size_t)m * ldc; };
    int m = m0;
    for (; ACC && (m1 - m >= 10 || m1 - m == 6); m += 6) kern6<ACC>(A + (size_t)m * lda, lda, P, k0, k1, bias, at(m), ldc, ncols);
    for (; m + 4 <= m1; m += 4) kern<4, ACC>(A + (size_t)m * lda, lda, P, k0, k1, bias, at(m), ldc, ncols);
    switch (m1 - m) {
        case 3: kern<3, ACC>(A + (size_t)m * lda, lda, P, k0, k1, bias, at(m), ldc, ncols); break;
        case 2: kern<2, ACC>(A + (size_t)m * lda, lda, P, k0, k1, bias, at(m), ldc, ncols); break;
        case 1: kern<1, ACC>(A + (size_t)m * lda, lda, P, k0, k1, bias, at(m), ldc, ncols); break;
        default: break;
    }
}

// kern with a bf16 panel, widened in registers (exact widening; the same fma chain per element)
template <int MR>
static inline void kernb(const float *A, int lda, const uint16_t *P, int K, const float *bias, float *C, int ldc, int ncols) {
    float32x4_t c[MR][4];
    for (int r = 0; r < MR; r++)
        for (int j = 0; j < 4; j++) c[r][j] = vdupq_n_f32(0);
    for (int k = 0; k < K; k += 4) {
        float32x4_t a[MR];
        for (int r = 0; r < MR; r++) a[r] = vld1q_f32(A + (size_t)r * lda + k);
        const uint16_t *b = P + (size_t)k * 16;
#define STEP(kk)                                                                                    \
        {                                                                                           \
            const uint16x8_t u0 = vld1q_u16(b + kk * 16), u1 = vld1q_u16(b + kk * 16 + 8);           \
            float32x4_t b0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16));               \
            float32x4_t b1 = vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16));                        \
            float32x4_t b2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16));               \
            float32x4_t b3 = vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16));                        \
            for (int r = 0; r < MR; r++) {                                                          \
                c[r][0] = vfmaq_laneq_f32(c[r][0], b0, a[r], kk);                                   \
                c[r][1] = vfmaq_laneq_f32(c[r][1], b1, a[r], kk);                                   \
                c[r][2] = vfmaq_laneq_f32(c[r][2], b2, a[r], kk);                                   \
                c[r][3] = vfmaq_laneq_f32(c[r][3], b3, a[r], kk);                                   \
            }                                                                                       \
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

constexpr int kKChunk = 512;      // k values of a panel part (32 KB of the panel)
constexpr int kChunkRows = 128;   // the most rows a thread's work in parts may have

void sgemm(const float *A, int M, const PackedF32 &W, const float *bias, float *C, ThreadPool *pool, int nth, int lda) {
    const int K = W.K, N = W.N, np = (N + 15) / 16;
    if (lda <= 0) lda = K;
    // padded bias so a panel can always read 16 values
    std::vector<float> bpad;
    if (bias) { bpad.assign((size_t)np * 16, 0.f); memcpy(bpad.data(), bias, N * 4); }
    const float *bp = bias ? bpad.data() : nullptr;
    const bool bf = !W.pb.empty();
    auto work = [&](int m0, int m1, int p0, int p1) {
        for (int pi = p0; pi < p1; pi++) {
            const float *P = bf ? nullptr : W.p.data() + (size_t)pi * K * 16;
            const uint16_t *PB = bf ? W.pb.data() + (size_t)pi * K * 16 : nullptr;
            int ncols = std::min(16, N - pi * 16);
            const float *bb = bp ? bp + pi * 16 : nullptr;
            int m = m0;
            if (bf) {
                for (; m + 4 <= m1; m += 4) kernb<4>(A + (size_t)m * lda, lda, PB, K, bb, C + (size_t)m * N + pi * 16, N, ncols);
                switch (m1 - m) {
                    case 3: kernb<3>(A + (size_t)m * lda, lda, PB, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                    case 2: kernb<2>(A + (size_t)m * lda, lda, PB, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                    case 1: kernb<1>(A + (size_t)m * lda, lda, PB, K, bb, C + (size_t)m * N + pi * 16, N, ncols); break;
                    default: break;
                }
                continue;
            }
            if (K <= kKChunk || m1 - m0 > kChunkRows) { kern_rows<false>(A, lda, m0, m1, P, 0, K, bb, C + pi * 16, N, ncols); continue; }
            // a long K with few rows (decision 0017): the panel in parts of kKChunk values of k
            // (each stays in the L1 cache for all the rows), the sums carried in T between parts
            float T[kChunkRows * 16];
            memset(T, 0, sizeof(float) * 16 * (m1 - m0));   // the sums start at +0, as in kern
            for (int k0 = 0; k0 < K; k0 += kKChunk) kern_rows<true>(A, lda, m0, m1, P, k0, std::min(K, k0 + kKChunk), nullptr, T, 16, 16);
            for (int r = m0; r < m1; r++) {
                float out[16];
                for (int j = 0; j < 4; j++) {
                    float32x4_t v = vld1q_f32(T + (r - m0) * 16 + j * 4);
                    if (bb) v = vaddq_f32(v, vld1q_f32(bb + j * 4));
                    vst1q_f32(out + j * 4, v);
                }
                memcpy(C + (size_t)r * N + pi * 16, out, ncols * 4);
            }
        }
    };
    if (!pool || nth <= 1) { work(0, M, 0, np); return; }
    const bool by_rows = np < 2 * nth && M >= 8 * nth;
    pool->run(nth, [&](int tid, int n) {
        int a, b;
        if (by_rows) { ThreadPool::split(M, tid, n, 4, a, b); work(a, b, 0, np); }
        else { ThreadPool::split(np, tid, n, 1, a, b); work(0, M, a, b); }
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

void gelu_erf_inplace(float *x, size_t n) {
    size_t i = 0;
    const float32x4_t rs2 = vdupq_n_f32(0.70710678118654752f), one = vdupq_n_f32(1.f), half = vdupq_n_f32(0.5f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t z = vmulq_f32(v, rs2), az = vabsq_f32(z);
        float32x4_t t = vdivq_f32(one, vfmaq_f32(one, az, vdupq_n_f32(0.3275911f)));
        float32x4_t p = vdupq_n_f32(1.061405429f);
        p = vfmaq_f32(vdupq_n_f32(-1.453152027f), p, t);
        p = vfmaq_f32(vdupq_n_f32(1.421413741f), p, t);
        p = vfmaq_f32(vdupq_n_f32(-0.284496736f), p, t);
        p = vfmaq_f32(vdupq_n_f32(0.254829592f), p, t);
        p = vmulq_f32(p, t);
        float32x4_t e = vsubq_f32(one, vmulq_f32(p, exp_ps(vnegq_f32(vmulq_f32(az, az)))));
        e = vbslq_f32(vcltq_f32(z, vdupq_n_f32(0)), vnegq_f32(e), e);
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(half, v), vaddq_f32(one, e)));
    }
    for (; i < n; i++) x[i] = 0.5f * x[i] * (1.f + std::erf(x[i] * 0.70710678118654752f));
}

void elu_inplace(float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t e = vsubq_f32(exp_ps(v), vdupq_n_f32(1.f));
        vst1q_f32(x + i, vbslq_f32(vcgtq_f32(v, vdupq_n_f32(0)), v, e));
    }
    for (; i < n; i++) x[i] = x[i] > 0 ? x[i] : std::expm1(x[i]);
}

void silu_inplace(float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        vst1q_f32(x + i, vdivq_f32(v, vaddq_f32(vdupq_n_f32(1.f), exp_ps(vnegq_f32(v)))));
    }
    for (; i < n; i++) x[i] = x[i] / (1.f + std::exp(-x[i]));
}

// ---------------------------------------------------------------- f16 weights GEMV

void F16Mat::set(const float *W, int n, int k) {
    if (k % 16) throw std::runtime_error("gemv_f16: K must be a multiple of 16");
    N = n; K = k;
    w.resize((size_t)n * k);
    for (size_t i = 0; i < w.size(); i++) w[i] = (_Float16)W[i];
}

void gemv_f16(const float *x, int M, const F16Mat &W, const float *bias, float *y, ThreadPool *pool, int nth) {
    const int K = W.K, N = W.N;
    auto work = [&](int o0, int o1) {
        for (int o = o0; o < o1; o++) {
            const float16_t *w = (const float16_t *)W.w.data() + (size_t)o * K;
            for (int m = 0; m < M; m++) {
                const float *xm = x + (size_t)m * K;
                float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
                for (int k = 0; k < K; k += 16) {
                    float16x8_t w0 = vld1q_f16(w + k), w1 = vld1q_f16(w + k + 8);
                    s0 = vfmaq_f32(s0, vcvt_f32_f16(vget_low_f16(w0)), vld1q_f32(xm + k));
                    s1 = vfmaq_f32(s1, vcvt_high_f32_f16(w0), vld1q_f32(xm + k + 4));
                    s2 = vfmaq_f32(s2, vcvt_f32_f16(vget_low_f16(w1)), vld1q_f32(xm + k + 8));
                    s3 = vfmaq_f32(s3, vcvt_high_f32_f16(w1), vld1q_f32(xm + k + 12));
                }
                y[(size_t)m * N + o] = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) + (bias ? bias[o] : 0.f);
            }
        }
    };
    if (!pool || nth <= 1) { work(0, N); return; }
    pool->run(nth, [&](int tid, int n) { int a, b; ThreadPool::split(N, tid, n, 16, a, b); work(a, b); });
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

// FCVTAS rounds half away from zero as lround and saturates at the int32 range; lround's long
// has a low byte 0 for 2^31 <= y < 2^63 (such floats are multiples of 256), where the int32 is
// 0x7FFFFFFF, so those are set to 0. (Only a block with a denormal scale could get there.)
static inline int32x4_t round_as_lround(float32x4_t y) {
    const uint32x4_t big = vandq_u32(vcgeq_f32(y, vdupq_n_f32(2147483648.f)), vcltq_f32(y, vdupq_n_f32(9223372036854775808.f)));
    return vbicq_s32(vcvtaq_s32_f32(y), vreinterpretq_s32_u32(big));
}

void q8_round(const float *x, float id, int8_t *q, int n) {
    const float32x4_t v = vdupq_n_f32(id);
    for (int i = 0; i < n; i += 16) {
        const int32x4_t a0 = round_as_lround(vmulq_f32(vld1q_f32(x + i), v)), a1 = round_as_lround(vmulq_f32(vld1q_f32(x + i + 4), v));
        const int32x4_t a2 = round_as_lround(vmulq_f32(vld1q_f32(x + i + 8), v)), a3 = round_as_lround(vmulq_f32(vld1q_f32(x + i + 12), v));
        const int16x8_t h0 = vcombine_s16(vmovn_s32(a0), vmovn_s32(a1)), h1 = vcombine_s16(vmovn_s32(a2), vmovn_s32(a3));
        vst1q_s8(q + i, vcombine_s8(vmovn_s16(h0), vmovn_s16(h1)));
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
            q8_round(s, id, &q[(size_t)r * k + b * 32], 32);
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

void gemm_q8(const Q8Act &A, const Q8Mat &W, float *C, ThreadPool *pool, int nth) {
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
    pool->run(nth, [&](int tid, int n) { int a, b; ThreadPool::split(N, tid, n, 4, a, b); work(a, b); });
}

}  // namespace p40
