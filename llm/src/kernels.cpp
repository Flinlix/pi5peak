#include "kernels.h"

#include <arm_neon.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace g4 {

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v; memcpy(&v, &h, 2); return (float)v;
}
static inline uint16_t f32_to_fp16(float f) {
    __fp16 v = (__fp16)f; uint16_t h; memcpy(&h, &v, 2); return h;
}

void repack_q4_0(const uint8_t *src, int N, int K, Q4Mat &out) {
    out.N = N; out.K = K;
    const int nb = K / 32;
    size_t gb = out.group_bytes();
    out.data = (uint8_t *)aligned_alloc(64, (gb * (N / 4) + 63) / 64 * 64);
    for (int g = 0; g < N / 4; g++) {
        uint8_t *dst = out.data + gb * g;
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = dst + b * 72;
            for (int r = 0; r < 4; r++) {
                const uint8_t *s = src + ((size_t)(4 * g + r) * nb + b) * 18;
                memcpy(blk + 2 * r, s, 2);  // fp16 scale
                for (int c = 0; c < 4; c++)
                    for (int k = 0; k < 4; k++) blk[8 + c * 16 + r * 4 + k] = s[2 + 4 * c + k] ^ 0x88;
            }
        }
    }
}

void quantize_row_q4_0(const float *x, uint8_t *dst, int K) {
    for (int b = 0; b < K / 32; b++) {
        const float *v = x + b * 32;
        float amax = 0, max = 0;
        for (int j = 0; j < 32; j++) if (fabsf(v[j]) > amax) { amax = fabsf(v[j]); max = v[j]; }
        float d = max / -8.f, id = d ? 1.f / d : 0.f;
        uint8_t *o = dst + b * 18;
        uint16_t h = f32_to_fp16(d); memcpy(o, &h, 2);
        for (int j = 0; j < 16; j++) {
            int a = (int)fminf(15.f, v[j] * id + 8.5f), c = (int)fminf(15.f, v[j + 16] * id + 8.5f);
            o[2 + j] = (uint8_t)(a | (c << 4));
        }
    }
}

void dequant_row_q8_0(const uint8_t *src, float *dst, int K) {
    for (int b = 0; b < K / 32; b++) {
        uint16_t h; memcpy(&h, src + b * 34, 2);
        float d = fp16_to_f32(h);
        const int8_t *q = (const int8_t *)(src + b * 34 + 2);
        for (int j = 0; j < 32; j++) dst[b * 32 + j] = d * q[j];
    }
}

void dequant_row_q4_0(const uint8_t *src, float *dst, int K) {
    for (int b = 0; b < K / 32; b++) {
        uint16_t h; memcpy(&h, src + b * 18, 2);
        float d = fp16_to_f32(h);
        const uint8_t *q = src + b * 18 + 2;
        for (int j = 0; j < 16; j++) {
            dst[b * 32 + j] = d * ((q[j] & 15) - 8);
            dst[b * 32 + j + 16] = d * ((q[j] >> 4) - 8);
        }
    }
}

void quantize_act(const float *x, int K, ActQ &a) {
    for (int b = 0; b < K / 32; b++) {
        const float *v = x + b * 32;
        float32x4_t m = vdupq_n_f32(0);
        float32x4_t xv[8];
        for (int j = 0; j < 8; j++) { xv[j] = vld1q_f32(v + 4 * j); m = vmaxq_f32(m, vabsq_f32(xv[j])); }
        float amax = vmaxvq_f32(m);
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        int8_t *q = a.q + b * 32;
        int32x4_t i32[8];
        for (int j = 0; j < 8; j++) i32[j] = vcvtnq_s32_f32(vmulq_n_f32(xv[j], id));
        for (int j = 0; j < 8; j += 2) {
            int16x8_t s16 = vcombine_s16(vmovn_s32(i32[j]), vmovn_s32(i32[j + 1]));
            vst1_s8(q + 4 * j, vmovn_s16(s16));
        }
        a.d[b] = d * (1.f / 16.f);
        if (a.d8) a.d8[b] = d;
        if (a.sum) {
            int8x16_t q0 = vld1q_s8(q), q1 = vld1q_s8(q + 16);
            a.sum[b] = vaddlvq_s8(q0) + vaddlvq_s8(q1);
            if (a.d2) { a.d2[b] = 2.f * d; a.c3[b] = -3.f * d * (float)a.sum[b]; }
        }
    }
}

void gemv_q4(const Q4Mat &W, const ActQ &x, float *y, int g0, int g1) {
    const int nb = W.K / 32;
    const size_t gb = W.group_bytes();
    const uint8x16_t mhi = vdupq_n_u8(0xF0);
    for (int g = g0; g < g1; g++) {
        const uint8_t *w = W.data + gb * g;
        float32x4_t acc0 = vdupq_n_f32(0);
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            const uint8_t *w0 = w + b * 72, *w1 = w0 + 72;
#ifndef G4_PF
#define G4_PF 0
#endif
            if (G4_PF) __builtin_prefetch(w0 + G4_PF);
            const int8x16_t xl0 = vld1q_s8(x.q + b * 32), xh0 = vld1q_s8(x.q + b * 32 + 16);
            const int8x16_t xl1 = vld1q_s8(x.q + b * 32 + 32), xh1 = vld1q_s8(x.q + b * 32 + 48);
            uint8x16x4_t v0 = vld1q_u8_x4(w0 + 8);
            uint8x16x4_t v1 = vld1q_u8_x4(w1 + 8);
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vshlq_n_u8(v0.val[0], 4)), xl0, 0);
            s1 = vdotq_laneq_s32(s1, vreinterpretq_s8_u8(vshlq_n_u8(v1.val[0], 4)), xl1, 0);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v0.val[0], mhi)), xh0, 0);
            s1 = vdotq_laneq_s32(s1, vreinterpretq_s8_u8(vandq_u8(v1.val[0], mhi)), xh1, 0);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vshlq_n_u8(v0.val[1], 4)), xl0, 1);
            s1 = vdotq_laneq_s32(s1, vreinterpretq_s8_u8(vshlq_n_u8(v1.val[1], 4)), xl1, 1);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v0.val[1], mhi)), xh0, 1);
            s1 = vdotq_laneq_s32(s1, vreinterpretq_s8_u8(vandq_u8(v1.val[1], mhi)), xh1, 1);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vshlq_n_u8(v0.val[2], 4)), xl0, 2);
            s1 = vdotq_laneq_s32(s1, vreinterpretq_s8_u8(vshlq_n_u8(v1.val[2], 4)), xl1, 2);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v0.val[2], mhi)), xh0, 2);
            s1 = vdotq_laneq_s32(s1, vreinterpretq_s8_u8(vandq_u8(v1.val[2], mhi)), xh1, 2);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vshlq_n_u8(v0.val[3], 4)), xl0, 3);
            s1 = vdotq_laneq_s32(s1, vreinterpretq_s8_u8(vshlq_n_u8(v1.val[3], 4)), xl1, 3);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v0.val[3], mhi)), xh0, 3);
            s1 = vdotq_laneq_s32(s1, vreinterpretq_s8_u8(vandq_u8(v1.val[3], mhi)), xh1, 3);
            float32x4_t d0 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(w0))), x.d[b]);
            float32x4_t d1 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(w1))), x.d[b + 1]);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s0), d0);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s1), d1);  // one chain: same order as gemm_q4
        }
        for (; b < nb; b++) {
            const uint8_t *w0 = w + b * 72;
            const int8x16_t xl0 = vld1q_s8(x.q + b * 32), xh0 = vld1q_s8(x.q + b * 32 + 16);
            uint8x16x4_t v0 = vld1q_u8_x4(w0 + 8);
            int32x4_t s0 = vdupq_n_s32(0);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vshlq_n_u8(v0.val[0], 4)), xl0, 0);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v0.val[0], mhi)), xh0, 0);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vshlq_n_u8(v0.val[1], 4)), xl0, 1);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v0.val[1], mhi)), xh0, 1);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vshlq_n_u8(v0.val[2], 4)), xl0, 2);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v0.val[2], mhi)), xh0, 2);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vshlq_n_u8(v0.val[3], 4)), xl0, 3);
            s0 = vdotq_laneq_s32(s0, vreinterpretq_s8_u8(vandq_u8(v0.val[3], mhi)), xh0, 3);
            float32x4_t d0 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(w0))), x.d[b]);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s0), d0);
        }
        vst1q_f32(y + 4 * g, acc0);
    }
}

// M tokens at once. Row groups outermost so each weight byte is read from DRAM once;
// per group and block the 4 rows are unpacked once and used for every token (activations
// of all M tokens stay in L1/L2). Tiles of 4 tokens, two sdot chains per token for ILP.
#define G4_DOT4(sa, sb, xl, xh)                                         \
    sa = vdotq_laneq_s32(sa, lo[0], xl, 0); sb = vdotq_laneq_s32(sb, hi[0], xh, 0); \
    sa = vdotq_laneq_s32(sa, lo[1], xl, 1); sb = vdotq_laneq_s32(sb, hi[1], xh, 1); \
    sa = vdotq_laneq_s32(sa, lo[2], xl, 2); sb = vdotq_laneq_s32(sb, hi[2], xh, 2); \
    sa = vdotq_laneq_s32(sa, lo[3], xl, 3); sb = vdotq_laneq_s32(sb, hi[3], xh, 3);

template <int MT>
static inline void gemm_tile(const uint8_t *w, int nb, const ActQ *x, float *Y, int ldy, int g) {
    const uint8x16_t mhi = vdupq_n_u8(0xF0);
    // one accumulator per token, blocks in order: bitwise what gemv_q4 computes for one token
    float32x4_t acc[MT];
    for (int t = 0; t < MT; t++) acc[t] = vdupq_n_f32(0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *w0 = w + b * 72;
        uint8x16x4_t v = vld1q_u8_x4(w0 + 8);
        int8x16_t lo[4], hi[4];
        for (int c = 0; c < 4; c++) {
            lo[c] = vreinterpretq_s8_u8(vshlq_n_u8(v.val[c], 4));
            hi[c] = vreinterpretq_s8_u8(vandq_u8(v.val[c], mhi));
        }
        const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(w0)));
        for (int t = 0; t < MT; t++) {
            const int8x16_t xl = vld1q_s8(x[t].q + b * 32), xh = vld1q_s8(x[t].q + b * 32 + 16);
            int32x4_t z = vdupq_n_s32(0);
            z = vdotq_laneq_s32(z, lo[0], xl, 0); z = vdotq_laneq_s32(z, hi[0], xh, 0);
            z = vdotq_laneq_s32(z, lo[1], xl, 1); z = vdotq_laneq_s32(z, hi[1], xh, 1);
            z = vdotq_laneq_s32(z, lo[2], xl, 2); z = vdotq_laneq_s32(z, hi[2], xh, 2);
            z = vdotq_laneq_s32(z, lo[3], xl, 3); z = vdotq_laneq_s32(z, hi[3], xh, 3);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(z), vmulq_n_f32(dw, x[t].d[b]));
        }
    }
    for (int t = 0; t < MT; t++) vst1q_f32(Y + (size_t)t * ldy + 4 * g, acc[t]);
}

void gemm_q4(const Q4Mat &W, const ActQ *x, int M, float *Y, int ldy, int g0, int g1) {
    const int nb = W.K / 32;
    const size_t gb = W.group_bytes();
    for (int g = g0; g < g1; g++) {
        const uint8_t *w = W.data + gb * g;
        int m = 0;
        for (; m + 8 <= M; m += 8) gemm_tile<8>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g);
        switch (M - m) {
            case 7: gemm_tile<7>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
            case 6: gemm_tile<6>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
            case 5: gemm_tile<5>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
            case 4: gemm_tile<4>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
            case 3: gemm_tile<3>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
            case 2: gemm_tile<2>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
            case 1: gemm_tile<1>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
        }
    }
}

void quantize_q2_rows(const float *src, int N, int K, Q2Mat &out) {
    out.N = N; out.K = K;
    const int nb = K / 32;
    const size_t gb = out.group_bytes();
    out.data = (uint8_t *)aligned_alloc(64, (gb * (N / 4) + 63) / 64 * 64);
    for (int g = 0; g < N / 4; g++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = out.data + gb * g + b * 40;
            memset(blk + 8, 0, 32);
            for (int r = 0; r < 4; r++) {
                const float *v = src + (size_t)(4 * g + r) * K + b * 32;
                // scale minimizing squared error over a few candidates of d = amax/3 * f
                float amax = 0; for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
                float best_d = amax / 3.f, best_e = INFINITY;
                for (float f = 0.5f; f <= 1.21f; f += 0.05f) {
                    float d = amax / 3.f * f; if (d == 0) break;
                    float e = 0;
                    for (int j = 0; j < 32; j++) { int q = (int)lrintf((v[j] / d + 3.f) * 0.5f); q = q < 0 ? 0 : q > 3 ? 3 : q; float dq = d * (2 * q - 3) - v[j]; e += dq * dq; }
                    if (e < best_e) { best_e = e; best_d = d; }
                }
                uint16_t h = f32_to_fp16(best_d); memcpy(blk + 2 * r, &h, 2);
                float id = best_d ? 1.f / best_d : 0.f;
                for (int j = 0; j < 32; j++) {
                    int q = (int)lrintf((v[j] * id + 3.f) * 0.5f); q = q < 0 ? 0 : q > 3 ? 3 : q;
                    int c = j / 4, i = j % 4, vv = c / 4, f = c % 4;
                    blk[8 + vv * 16 + 4 * r + i] |= (uint8_t)(q << (2 * f));
                }
            }
        }
    }
}

template <int MT>
static inline void gemm_q2_tile(const uint8_t *w, int nb, const ActQ *x, float *Y, int ldy, int g) {
    // one token: fields 0..2 are masked in place (values 4^f * q, all positive as int8) and the
    // field sums are recombined exactly with shift-right-accumulate; field 3 is shifted down (0..3).
    const uint8x16_t m0 = vdupq_n_u8(0x03), m1 = vdupq_n_u8(0x0C), m2 = vdupq_n_u8(0x30);
    float32x4_t acc[MT];
    for (int t = 0; t < MT; t++) acc[t] = vdupq_n_f32(0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *w0 = w + b * 40;
        uint8x16_t v0 = vld1q_u8(w0 + 8), v1 = vld1q_u8(w0 + 24);
        int8x16_t a0 = vreinterpretq_s8_u8(vandq_u8(v0, m0)), a1 = vreinterpretq_s8_u8(vandq_u8(v0, m1));
        int8x16_t a2 = vreinterpretq_s8_u8(vandq_u8(v0, m2)), a3 = vreinterpretq_s8_u8(vshrq_n_u8(v0, 6));
        int8x16_t b0 = vreinterpretq_s8_u8(vandq_u8(v1, m0)), b1 = vreinterpretq_s8_u8(vandq_u8(v1, m1));
        int8x16_t b2 = vreinterpretq_s8_u8(vandq_u8(v1, m2)), b3 = vreinterpretq_s8_u8(vshrq_n_u8(v1, 6));
        const float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(w0)));
        if constexpr (MT > 1) {
            // several tokens: fields 1 and 2 shifted down once here (all fields 0..3), then two
            // dot chains per token and one add; the same integer sum as below, so the same scores
            a1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v0, 2), m0)); a2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v0, 4), m0));
            b1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v1, 2), m0)); b2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v1, 4), m0));
            for (int t = 0; t < MT; t++) {
                const int8x16_t xl = vld1q_s8(x[t].q + b * 32), xh = vld1q_s8(x[t].q + b * 32 + 16);
                int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
                s0 = vdotq_laneq_s32(s0, a0, xl, 0); s1 = vdotq_laneq_s32(s1, a2, xl, 2);
                s0 = vdotq_laneq_s32(s0, b0, xh, 0); s1 = vdotq_laneq_s32(s1, b2, xh, 2);
                s0 = vdotq_laneq_s32(s0, a1, xl, 1); s1 = vdotq_laneq_s32(s1, a3, xl, 3);
                s0 = vdotq_laneq_s32(s0, b1, xh, 1); s1 = vdotq_laneq_s32(s1, b3, xh, 3);
                s0 = vaddq_s32(s0, s1);
                acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(s0), vmulq_n_f32(dw, x[t].d2[b]));
                acc[t] = vfmaq_n_f32(acc[t], dw, x[t].c3[b]);
            }
            continue;
        }
        for (int t = 0; t < MT; t++) {
            const int8x16_t xl = vld1q_s8(x[t].q + b * 32), xh = vld1q_s8(x[t].q + b * 32 + 16);
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0), s2 = vdupq_n_s32(0);
            s0 = vdotq_laneq_s32(s0, a0, xl, 0); s0 = vdotq_laneq_s32(s0, b0, xh, 0);
            s1 = vdotq_laneq_s32(s1, a1, xl, 1); s1 = vdotq_laneq_s32(s1, b1, xh, 1);
            s2 = vdotq_laneq_s32(s2, a2, xl, 2); s2 = vdotq_laneq_s32(s2, b2, xh, 2);
            s0 = vdotq_laneq_s32(s0, a3, xl, 3); s0 = vdotq_laneq_s32(s0, b3, xh, 3);
            s0 = vsraq_n_s32(s0, s1, 2);
            s0 = vsraq_n_s32(s0, s2, 4);
            // sum (2q-3) x = 2 sum q x - 3 sum x  ->  dw*d*(2 isum) + dw*(-3 d sum); the two
            // factors come precomputed (quantize_act)
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(s0), vmulq_n_f32(dw, x[t].d2[b]));
            acc[t] = vfmaq_n_f32(acc[t], dw, x[t].c3[b]);
        }
    }
    for (int t = 0; t < MT; t++) vst1q_f32(Y + (size_t)t * ldy + 4 * g, acc[t]);
}

void gemm_q2(const Q2Mat &W, const ActQ *x, int M, float *Y, int ldy, int g0, int g1) {
    const int nb = W.K / 32;
    const size_t gb = W.group_bytes();
    for (int g = g0; g < g1; g++) {
        const uint8_t *w = W.data + gb * g;
        __builtin_prefetch(w + gb);
        int m = 0;
        for (; m + 4 <= M; m += 4) gemm_q2_tile<4>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g);
        switch (M - m) {
            case 3: gemm_q2_tile<3>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
            case 2: gemm_q2_tile<2>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
            case 1: gemm_q2_tile<1>(w, nb, x + m, Y + (size_t)m * ldy, ldy, g); break;
        }
    }
}

float dot_q8_row(const uint8_t *row, const ActQ &x, int K) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int b = 0; b < K / 32; b++) {
        const uint8_t *blk = row + b * 34;
        uint16_t h; memcpy(&h, blk, 2);
        int8x16_t w0 = vld1q_s8((const int8_t *)blk + 2), w1 = vld1q_s8((const int8_t *)blk + 18);
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x.q + b * 32));
        s = vdotq_s32(s, w1, vld1q_s8(x.q + b * 32 + 16));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), fp16_to_f32(h) * x.d8[b]);
    }
    return vaddvq_f32(acc);
}

template <int MT>
static inline void gemm_q8_row(const uint8_t *row, const ActQ *x, int K, float *Y, int ldy, int r) {
    float32x4_t acc[MT];
    for (int t = 0; t < MT; t++) acc[t] = vdupq_n_f32(0);
    for (int b = 0; b < K / 32; b++) {
        const uint8_t *blk = row + b * 34;
        uint16_t h; memcpy(&h, blk, 2);
        const float dw = fp16_to_f32(h);
        int8x16_t w0 = vld1q_s8((const int8_t *)blk + 2), w1 = vld1q_s8((const int8_t *)blk + 18);
        for (int t = 0; t < MT; t++) {
            int32x4_t s = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x[t].q + b * 32));
            s = vdotq_s32(s, w1, vld1q_s8(x[t].q + b * 32 + 16));
            acc[t] = vfmaq_n_f32(acc[t], vcvtq_f32_s32(s), dw * x[t].d8[b]);
        }
    }
    for (int t = 0; t < MT; t++) Y[(size_t)t * ldy + r] = vaddvq_f32(acc[t]);
}

void gemm_q8(const Q8Mat &W, const ActQ *x, int M, float *Y, int ldy, int r0, int r1) {
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = W.data + W.row_bytes() * r;
        int m = 0;
        for (; m + 4 <= M; m += 4) gemm_q8_row<4>(row, x + m, W.K, Y + (size_t)m * ldy, ldy, r);
        switch (M - m) {
            case 3: gemm_q8_row<3>(row, x + m, W.K, Y + (size_t)m * ldy, ldy, r); break;
            case 2: gemm_q8_row<2>(row, x + m, W.K, Y + (size_t)m * ldy, ldy, r); break;
            case 1: gemm_q8_row<1>(row, x + m, W.K, Y + (size_t)m * ldy, ldy, r); break;
        }
    }
}

void gemv_q8(const Q8Mat &W, const ActQ &x, float *y, int r0, int r1) {
    for (int r = r0; r < r1; r++) y[r] = dot_q8_row(W.data + W.row_bytes() * r, x, W.K);
}

float sum_sq(const float *x, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
        a0 = vfmaq_f32(a0, v0, v0); a1 = vfmaq_f32(a1, v1, v1);
    }
    float s = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; i++) s += x[i] * x[i];
    return s;
}

void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float s = 1.f / sqrtf(sum_sq(x, n) / n + eps);
    int i = 0;
    if (w) {
        for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), s), vld1q_f32(w + i)));
        for (; i < n; i++) y[i] = x[i] * s * w[i];
    } else {
        for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_n_f32(vld1q_f32(x + i), s));
        for (; i < n; i++) y[i] = x[i] * s;
    }
}

// exp approximation (Cephes-style range reduction + degree-5 polynomial), rel. err ~1e-7
static inline float32x4_t v_exp(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.f)), vdupq_n_f32(88.f));
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500E-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, r);
    float32x4_t r2 = vmulq_f32(r, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), p, r2);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

void vec_exp_inplace(float *x, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, v_exp(vld1q_f32(x + i)));
    for (; i < n; i++) x[i] = expf(x[i]);
}

// gelu_tanh(g) = 0.5 g (1 + tanh(c (g + 0.044715 g^3))) = g * sigmoid(2c(g + 0.044715 g^3))
void gelu_tanh_mul(const float *g, const float *u, float *y, int n) {
    const float32x4_t k0 = vdupq_n_f32(-2.f * 0.7978845608028654f), k1 = vdupq_n_f32(0.044715f), one = vdupq_n_f32(1.f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(g + i);
        float32x4_t inner = vmulq_f32(x, vfmaq_f32(one, vmulq_f32(x, x), k1));  // x + 0.044715 x^3
        float32x4_t e = v_exp(vmulq_f32(inner, k0));                            // exp(-2c * inner)
        float32x4_t r = vdivq_f32(x, vaddq_f32(one, e));
        if (u) r = vmulq_f32(r, vld1q_f32(u + i));
        vst1q_f32(y + i, r);
    }
    for (; i < n; i++) {
        float x = g[i];
        float r = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        y[i] = u ? r * u[i] : r;
    }
}

}  // namespace g4
