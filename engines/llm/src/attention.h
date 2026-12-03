// Multi-query attention kernels shared by the model and the drafter: NH query heads, one KV
// head (fp16 rows). Positions are cut into chunks at fixed multiples of kChunk; every chunk
// yields (max, sum, unnormalized o) and attn_merge combines chunks in order, so the result
// does not depend on how work is split.
#pragma once
#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "g4/kernels.h"

namespace g4 {

static constexpr int kChunk = 256;

// q: NH heads x hd (f32, contiguous); positions [ja, jb) of K/V; sc scratch >= (jb-ja)*NH;
// o: NH x hd unnormalized; ml[0..NH) max, ml[8..8+NH) sum
template <int NH>
static inline void attn_chunk(const float *q, const uint16_t *Kc, const uint16_t *Vc, int hd, int ja, int jb,
                              float *sc, float *o, float *ml) {
    static_assert(NH == 4 || NH == 8, "heads");
    const int len = jb - ja;
    for (int j = 0; j < len; j++) {
        const uint16_t *kr = Kc + (size_t)(ja + j) * hd;
        float32x4_t acc[NH];
        for (int h = 0; h < NH; h++) acc[h] = vdupq_n_f32(0);
        for (int i = 0; i < hd; i += 8) {
            float16x8_t kk = vreinterpretq_f16_u16(vld1q_u16(kr + i));
            float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kk)), k1 = vcvt_high_f32_f16(kk);
            for (int h = 0; h < NH; h++) {
                acc[h] = vfmaq_f32(acc[h], vld1q_f32(q + h * hd + i), k0);
                acc[h] = vfmaq_f32(acc[h], vld1q_f32(q + h * hd + i + 4), k1);
            }
        }
        for (int h = 0; h < NH; h++) sc[j * NH + h] = vaddvq_f32(acc[h]);
    }
    float mx[NH], sum[NH];
    for (int h = 0; h < NH; h++) { mx[h] = -INFINITY; sum[h] = 0; }
    for (int j = 0; j < len; j++)
        for (int h = 0; h < NH; h++) mx[h] = std::max(mx[h], sc[j * NH + h]);
    for (int j = 0; j < len; j++)
        for (int h = 0; h < NH; h++) sc[j * NH + h] -= mx[h];
    vec_exp_inplace(sc, len * NH);
    for (int j = 0; j < len; j++)
        for (int h = 0; h < NH; h++) sum[h] += sc[j * NH + h];
    for (int i = 0; i < hd; i += 8) {
        float32x4_t a0[NH], a1[NH];
        for (int h = 0; h < NH; h++) { a0[h] = vdupq_n_f32(0); a1[h] = vdupq_n_f32(0); }
        const uint16_t *vp = Vc + (size_t)ja * hd + i;
        for (int j = 0; j < len; j++) {
            float16x8_t vv = vreinterpretq_f16_u16(vld1q_u16(vp + (size_t)j * hd));
            float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vv)), v1 = vcvt_high_f32_f16(vv);
            float32x4_t p0 = vld1q_f32(sc + j * NH);
            a0[0] = vfmaq_laneq_f32(a0[0], v0, p0, 0); a1[0] = vfmaq_laneq_f32(a1[0], v1, p0, 0);
            a0[1] = vfmaq_laneq_f32(a0[1], v0, p0, 1); a1[1] = vfmaq_laneq_f32(a1[1], v1, p0, 1);
            a0[2] = vfmaq_laneq_f32(a0[2], v0, p0, 2); a1[2] = vfmaq_laneq_f32(a1[2], v1, p0, 2);
            a0[3] = vfmaq_laneq_f32(a0[3], v0, p0, 3); a1[3] = vfmaq_laneq_f32(a1[3], v1, p0, 3);
            if constexpr (NH == 8) {
                float32x4_t p1 = vld1q_f32(sc + j * NH + 4);
                a0[4] = vfmaq_laneq_f32(a0[4], v0, p1, 0); a1[4] = vfmaq_laneq_f32(a1[4], v1, p1, 0);
                a0[5] = vfmaq_laneq_f32(a0[5], v0, p1, 1); a1[5] = vfmaq_laneq_f32(a1[5], v1, p1, 1);
                a0[6] = vfmaq_laneq_f32(a0[6], v0, p1, 2); a1[6] = vfmaq_laneq_f32(a1[6], v1, p1, 2);
                a0[7] = vfmaq_laneq_f32(a0[7], v0, p1, 3); a1[7] = vfmaq_laneq_f32(a1[7], v1, p1, 3);
            }
        }
        for (int h = 0; h < NH; h++) {
            vst1q_f32(o + h * hd + i, a0[h]);
            vst1q_f32(o + h * hd + i + 4, a1[h]);
        }
    }
    for (int h = 0; h < NH; h++) { ml[h] = mx[h]; ml[8 + h] = sum[h]; }
}

// out[h][d] = sum_c w_c o_c[h][d] / sum_c w_c l_c, w_c = exp(m_c - max_c m_c); chunks in order.
// o_c are slot_stride floats apart, ml_c 16 floats apart.
template <int NH>
static inline void attn_merge(int nc, const float *o, const float *ml, int hd, int slot_stride, float *out) {
    for (int h = 0; h < NH; h++) {
        float m = -INFINITY;
        for (int c = 0; c < nc; c++) m = std::max(m, ml[c * 16 + h]);
        float w[520], tot = 0;  // ctx up to 131072 at 256 per chunk
        for (int c = 0; c < nc; c++) { w[c] = expf(ml[c * 16 + h] - m); tot += w[c] * ml[c * 16 + 8 + h]; }
        const float inv = 1.f / tot;
        float *oh = out + h * hd;
        for (int d = 0; d < hd; d += 4) {
            float32x4_t acc = vdupq_n_f32(0);
            for (int c = 0; c < nc; c++) acc = vfmaq_n_f32(acc, vld1q_f32(o + (size_t)c * slot_stride + h * hd + d), w[c]);
            vst1q_f32(oh + d, vmulq_n_f32(acc, inv));
        }
    }
}

}  // namespace g4
