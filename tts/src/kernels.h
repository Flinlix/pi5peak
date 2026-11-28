// NEON kernels for the Cortex-A76: packed f32 GEMM (Mimi), f16-weight GEMV (flow head),
// Q8_0 x Q8_0 int8 dot-product GEMM (flow-LM transformer).
#pragma once
#include <cstdint>
#include <vector>

namespace p40 {

class ThreadPool;

// Weights W [N][K] (y = x W^T) packed in panels of 16 output columns: [N/16][K][16], zero padded.
struct PackedF32 {
    int N = 0, K = 0;
    std::vector<float> p;
    // bf16 instead (to_bf16: p rounded to nearest even, p freed): sgemm widens the values in
    // registers (exact) and computes as with p; the weights are not the checkpoint's (not exact)
    std::vector<uint16_t> pb;
    void pack(const float *W, int N, int K);
    void to_bf16();
};
// C[M][N] = A[M][K] W^T + bias (bias may be null). Threads split the work.
// lda: row stride of A in floats (default K); lets a causal conv read a sliding window in place.
void sgemm(const float *A, int M, const PackedF32 &W, const float *bias, float *C, ThreadPool *pool, int nth, int lda = 0);

// Vectorized elementwise math (exp: cephes-style polynomial; erf: Abramowitz-Stegun 7.1.26).
void gelu_erf_inplace(float *x, size_t n);
void elu_inplace(float *x, size_t n);
void silu_inplace(float *x, size_t n);

// Weights in fp16 (exact for bf16 checkpoint values), [N][K].
struct F16Mat {
    int N = 0, K = 0;
    std::vector<_Float16> w;
    void set(const float *W, int N, int K);
};
// y[N] = W x + bias, for one or a few rows (M <= 4).
void gemv_f16(const float *x, int M, const F16Mat &W, const float *bias, float *y, ThreadPool *pool, int nth);

// Q8_0 weights: per 32 values along K one scale (f16 rounded, like GGML) and 32 int8.
// Stored in groups of 4 rows: per block of 32, 4 f32 scales then 128 bytes where chunk c (4 bytes)
// of the 4 rows lies at [c][row][4], so one vdotq_laneq covers 4 rows x 4 values.
struct Q8Mat {
    int N = 0, K = 0;
    std::vector<uint8_t> g;     // [N/4][K/32][16 + 128]
    void quantize(const float *W, int N, int K);
};
struct Q8Act {
    int M = 0, K = 0;
    std::vector<int8_t> q;      // [M][K]
    std::vector<float> d;       // [M][K/32]
    void quantize(const float *x, int M, int K);
};
// q[i] = (int8_t)std::lround(x[i] * id) for n a multiple of 16, bit for bit for every float
// (the int8 is the low byte of the rounded integer, as the cast from long;
// tests/q8_round_check.cpp checks all 2^32 floats)
void q8_round(const float *x, float id, int8_t *q, int n);
// C[M][N] = A W^T with A quantized to Q8_0 per 32 (as GGML's q8_0 x q8_0 dot).
void gemm_q8(const Q8Act &A, const Q8Mat &W, float *C, ThreadPool *pool, int nth);

}  // namespace p40
