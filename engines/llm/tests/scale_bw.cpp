// Q4 block scales stored in 12 bits instead of 16: is the unpacking hidden under the memory time?
// The Q4_0 scales of the model are bf16 values in fp16 (the low 3 mantissa bits are zero) and
// span few exponents per matrix, so a scale is a byte (sign and the 7 kept mantissa bits) plus a
// 4-bit exponent code (a table per matrix), losslessly. Layout per 4-row group and 4 blocks:
// 16 bytes (sign, mantissa), 8 bytes of codes, then the 4 blocks' 64-byte nibbles as now (one
// sequential stream): 70 bytes per block instead of 72. This times gemv_q4 against the same GEMV on that layout,
// over about 640 MB (cold in the caches), and checks the rebuilt scales of every matrix of the
// model file against the stored ones.
// usage: scale_bw [model.g4w]
#include <arm_neon.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../src/kernels.h"
#include "../src/model.h"
#include "../src/threadpool.h"
#include "../src/weightfile.h"
using namespace g4;
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Q4S {
    int N = 0, K = 0;
    std::vector<uint8_t> data;   // per group, per 4 blocks: 24 bytes of scale codes, 256 of nibbles
    uint8_t tbl[16] = {};        // code -> exponent field << 2 (the fp16 high byte's bits 2..6)
    size_t group_bytes() const { return (size_t)K / 32 * 70; }
};

// false if a scale is not representable (low mantissa bits set, or more than 16 exponents)
static bool to_q4s(const Q4Mat &W, Q4S &o) {
    o.N = W.N; o.K = W.K;
    const int nb = W.K / 32, G = W.N / 4;
    int lo = 31, hi = 0;
    for (int g = 0; g < G; g++)
        for (int b = 0; b < nb; b++)
            for (int r = 0; r < 4; r++) {
                uint16_t h; memcpy(&h, W.data + W.group_bytes() * g + b * 72 + 2 * r, 2);
                if (h & 7) return false;
                const int e = (h >> 10) & 31;
                lo = std::min(lo, e); hi = std::max(hi, e);
            }
    if (hi - lo > 15) return false;
    for (int c = 0; c < 16; c++) o.tbl[c] = (uint8_t)(std::min(lo + c, 31) << 2);
    o.data.assign(o.group_bytes() * G, 0);
    for (int g = 0; g < G; g++) {
        const uint8_t *src = W.data + W.group_bytes() * g;
        uint8_t *dst = o.data.data() + o.group_bytes() * g;
        for (int b = 0; b < nb; b++) {
            memcpy(dst + (b / 4) * 280 + 24 + (b % 4) * 64, src + b * 72 + 8, 64);
            uint8_t *qa = dst + (b / 4) * 280, *qb = qa + 16;
            for (int r = 0; r < 4; r++) {
                uint16_t h; memcpy(&h, src + b * 72 + 2 * r, 2);
                const int j = (b % 4) * 4 + r;   // scale j of the quad
                qa[j] = (uint8_t)(((h >> 8) & 0x80) | ((h >> 3) & 0x7f));
                const int code = ((h >> 10) & 31) - lo;
                qb[j % 8] |= (uint8_t)(code << (j < 8 ? 0 : 4));
            }
        }
    }
    return true;
}

// the 16 fp16 scales of 4 blocks: u16x8 for blocks 0-1 and 2-3
static inline void decode16(const uint8_t *q, const uint8x16_t tbl, uint16x8_t &s01, uint16x8_t &s23) {
    const uint8x16_t a = vld1q_u8(q);
    const uint8x8_t bp = vld1_u8(q + 16);
    const uint8x16_t code = vcombine_u8(vand_u8(bp, vdup_n_u8(15)), vshr_n_u8(bp, 4));
    const uint8x16_t hi = vorrq_u8(vorrq_u8(vandq_u8(a, vdupq_n_u8(0x80)), vqtbl1q_u8(tbl, code)), vandq_u8(vshrq_n_u8(a, 5), vdupq_n_u8(3)));
    const uint8x16_t lo = vshlq_n_u8(a, 3);
    s01 = vreinterpretq_u16_u8(vzip1q_u8(lo, hi));
    s23 = vreinterpretq_u16_u8(vzip2q_u8(lo, hi));
}

// two blocks with their two dot chains interleaved, as gemv_q4 (and its accumulation order)
static inline void pair_q4s(const uint8_t *w0, const uint8_t *w1, const int8_t *xq, float xd0, float xd1,
                            uint16x4_t sc0, uint16x4_t sc1, float32x4_t &acc0) {
    const uint8x16_t mhi = vdupq_n_u8(0xF0);
    const int8x16_t xl0 = vld1q_s8(xq), xh0 = vld1q_s8(xq + 16), xl1 = vld1q_s8(xq + 32), xh1 = vld1q_s8(xq + 48);
    uint8x16x4_t v0 = vld1q_u8_x4(w0), v1 = vld1q_u8_x4(w1);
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
    const float32x4_t d0 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(sc0)), xd0);
    const float32x4_t d1 = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(sc1)), xd1);
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s0), d0);
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s1), d1);
}

static void gemv_q4s(const Q4S &W, const ActQ &x, float *y, int g0, int g1) {
    const int nb = W.K / 32;
    const size_t gb = W.group_bytes();
    const uint8x16_t tbl = vld1q_u8(W.tbl);
    for (int g = g0; g < g1; g++) {
        const uint8_t *w = W.data.data() + gb * g;
        float32x4_t acc0 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b += 4) {
            uint16x8_t s01, s23;
            const uint8_t *q = w + (b / 4) * 280, *n = q + 24;
            decode16(q, tbl, s01, s23);
            pair_q4s(n, n + 64, x.q + b * 32, x.d[b], x.d[b + 1], vget_low_u16(s01), vget_high_u16(s01), acc0);
            pair_q4s(n + 128, n + 192, x.q + (b + 2) * 32, x.d[b + 2], x.d[b + 3], vget_low_u16(s23), vget_high_u16(s23), acc0);
        }
        vst1q_f32(y + 4 * g, acc0);
    }
}

int main(int argc, char **argv) {
    // 1. the model's matrices: representable, and the GEMV bitwise equal
    if (argc > 1) {
        WeightFile wf(argv[1]);
        int ok = 0, bad = 0, diff = 0;
        size_t bytes_old = 0, bytes_new = 0;
        std::vector<int8_t> q(12288); std::vector<float> d(384), d8(384);
        for (size_t i = 0; i < q.size(); i++) q[i] = (int8_t)(rand() % 255 - 127);
        for (auto &v : d) v = 0.001f * (rand() % 100 + 1);
        ActQ a{q.data(), d.data(), d8.data(), nullptr};
        for (int l = 0; l < kLayers; l++)
            for (const char *mn : {"wqkv", "wo", "wgate", "wup", "wdown", "winp_gate", "wproj"}) {
                const Blob &b = wf.get("blk." + std::to_string(l) + "." + mn);
                Q4Mat W; W.N = b.meta[0]; W.K = b.meta[1]; W.data = const_cast<uint8_t *>(b.data);
                bytes_old += b.size;
                Q4S S;
                if (!to_q4s(W, S)) { bad++; bytes_new += b.size; continue; }
                ok++; bytes_new += S.data.size();
                std::vector<float> y0(W.N), y1(W.N);
                gemv_q4(W, a, y0.data(), 0, W.N / 4);
                gemv_q4s(S, a, y1.data(), 0, W.N / 4);
                if (memcmp(y0.data(), y1.data(), 4 * W.N)) diff++;
            }
        printf("model: %d matrices representable, %d not; %d with a different GEMV result; %.1f MB -> %.1f MB\n", ok, bad, diff, bytes_old / 1e6, bytes_new / 1e6);
    }
    // 2. timing over 60 x 10.6 MB (12288 x 1536), the scales bf16-like as in the model
    const int N = 12288, K = 1536, NM = 60;
    std::vector<uint8_t> src((size_t)N * K / 32 * 18);
    for (size_t i = 0; i < src.size(); i++) src[i] = rand();
    for (size_t blk = 0; blk < (size_t)N * K / 32; blk++) {
        __fp16 v = (__fp16)(0.0005f + 0.01f * (rand() % 1000) / 1000.f); uint16_t h; memcpy(&h, &v, 2);
        h &= 0xfff8; memcpy(src.data() + blk * 18, &h, 2);
    }
    std::vector<Q4Mat> mats(NM);
    std::vector<Q4S> smats(NM);
    for (int i = 0; i < NM; i++) { repack_q4_0(src.data(), N, K, mats[i]); if (!to_q4s(mats[i], smats[i])) { fprintf(stderr, "not representable\n"); return 1; } }
    std::vector<int8_t> q(K); std::vector<float> d(K / 32), d8(K / 32); for (auto &v : q) v = rand() % 50; for (auto &v : d) v = 0.01f;
    ActQ a{q.data(), d.data(), d8.data(), nullptr};
    std::vector<float> y(N);
    ThreadPool pool(4);
    for (int nth = 1; nth <= 3; nth++) {
        std::vector<double> to, tn;
        for (int r = 0; r < 12; r++) {
            for (int v = 0; v < 2; v++) {
                const bool nw = (v ^ (r & 1)) != 0;
                double t0 = ms();
                pool.run(nth, [&](int tid, int n) {
                    for (int i = 0; i < NM; i++) {
                        int G = N / 4, a0 = G * tid / n, b0 = G * (tid + 1) / n;
                        if (nw) gemv_q4s(smats[i], a, y.data(), a0, b0); else gemv_q4(mats[i], a, y.data(), a0, b0);
                        pool.barrier();
                    }
                });
                (nw ? tn : to).push_back(ms() - t0);
            }
        }
        std::sort(to.begin(), to.end()); std::sort(tn.begin(), tn.end());
        const double bo = (double)NM * mats[0].group_bytes() * (N / 4), bn = (double)NM * smats[0].group_bytes() * (N / 4);
        printf("threads %d: 72-byte blocks %.2f ms (%.2f GB/s) [%.2f, %.2f], 70-byte %.2f ms (%.2f GB/s) [%.2f, %.2f], time %+.2f %%\n", nth,
               to[6], bo / to[6] / 1e6, to[1], to[10], tn[6], bn / tn[6] / 1e6, tn[1], tn[10], 100 * (tn[6] / to[6] - 1));
    }
}
