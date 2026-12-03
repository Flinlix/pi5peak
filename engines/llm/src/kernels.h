// NEON kernels for Cortex-A76 (ARMv8.2-A + dotprod + fp16).
#pragma once
#include <cstddef>
#include <cstdint>

namespace g4 {

// Q4 weights repacked in groups of 4 rows. Per group and per 32-wide block: 4 fp16 scales
// (8 bytes) then 64 bytes of nibbles: chunk c (16 bytes) holds bytes 4c..4c+3 of each of the
// 4 rows' original Q4_0 block, XOR 0x88 so that (b<<4) and (b&0xF0) read as 16*(q-8).
struct Q4Mat {
    int N = 0, K = 0;           // rows (outputs), columns (inputs)
    uint8_t *data = nullptr;    // N/4 groups, each K/32 * 72 bytes
    size_t group_bytes() const { return (size_t)K / 32 * 72; }
};

struct ActQ;
// 2-bit weights (screening only), 4 rows interleaved. Per group and 32-wide block: 4 fp16
// scales then 32 bytes. Weight value = d * (2q - 3), q in 0..3. Byte 4r+i of 16-byte vector v,
// 2-bit field f, holds row r, column 4(4v+f)+i.
struct Q2Mat {
    int N = 0, K = 0;
    uint8_t *data = nullptr;
    size_t group_bytes() const { return (size_t)K / 32 * 40; }
};
void quantize_q2_rows(const float *src, int N, int K, Q2Mat &out);  // allocates; N % 4 == 0
// y[r] (ranking scores, not exact logits) for row groups [g0, g1); M tokens
void gemm_q2(const Q2Mat &W, const ActQ *x, int M, float *Y, int ldy, int g0, int g1);

// Plain Q8_0 rows as in GGUF (34 bytes per 32 weights).
struct Q8Mat {
    int N = 0, K = 0;
    const uint8_t *data = nullptr;
    size_t row_bytes() const { return (size_t)K / 32 * 34; }
};

// Activations quantized per 32-block to int8; d holds the block scale / 16 (Q4 path
// folds the 16x from the nibble trick) and d8 the plain block scale (Q8 path).
struct ActQ {
    int8_t *q = nullptr;
    float *d = nullptr;
    float *d8 = nullptr;
    int32_t *sum = nullptr;  // per block: sum of the int8 values (2-bit screen correction), optional
    // per block, with sum: the 2-bit screen's two factors, 2 d8 and -3 d8 sum, made once here
    // instead of for every row group of the screen (the same float expressions: bitwise equal)
    float *d2 = nullptr, *c3 = nullptr;
};

// Repack GGUF Q4_0 rows (N x K) into a Q4Mat (allocates).
void repack_q4_0(const uint8_t *src, int N, int K, Q4Mat &out);
// Quantize f32 rows to Q4_0 (GGUF layout); used to build the LM-head screening matrix.
void quantize_row_q4_0(const float *x, uint8_t *dst, int K);
void dequant_row_q8_0(const uint8_t *src, float *dst, int K);
void dequant_row_q4_0(const uint8_t *src, float *dst, int K);

// Quantize x[K] to int8 blocks.
void quantize_act(const float *x, int K, ActQ &a);

// y[r] = W[r,:] . x for row groups [g0, g1) of a Q4Mat (rows 4*g0 .. 4*g1-1).
void gemv_q4(const Q4Mat &W, const ActQ &x, float *y, int g0, int g1);
// Y[m][r] for M tokens (x[m] quantized; Y row stride ldy).
void gemm_q4(const Q4Mat &W, const ActQ *x, int M, float *Y, int ldy, int g0, int g1);
// dot of Q8_0 rows with activation (rows r0..r1-1)
void gemv_q8(const Q8Mat &W, const ActQ &x, float *y, int r0, int r1);
// M tokens, rows r0..r1-1, Y[m*ldy + r]; each row read once for all tokens; bitwise equal per token for any M
void gemm_q8(const Q8Mat &W, const ActQ *x, int M, float *Y, int ldy, int r0, int r1);
float dot_q8_row(const uint8_t *row, const ActQ &x, int K);

// elementwise
void rmsnorm(const float *x, const float *w, float *y, int n, float eps);  // w may be null
float sum_sq(const float *x, int n);
void gelu_tanh_mul(const float *g, const float *u, float *y, int n);         // y = gelu(g)*u (u may be null)
void vec_exp_inplace(float *x, int n);

}  // namespace g4
