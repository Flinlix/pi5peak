// NEON kernels for the Cortex-A76 used by the parakeet encoder and decoder (model.cpp, Lin):
// int8 x int8 GEMM with block scales (gemm_i8, the default I8 path, decision 0003), the packed
// f32 GEMM (the attention's per-head GEMMs and the F32 path), the f16-weight GEMM (the F16
// path), the Q8_0 GEMM (the Q8 path), and the elementwise math of the conformer layers.
#pragma once
#include <cstdint>
#include <vector>

namespace stt {

class ThreadPool;

// Weights W [N][K] (y = x W^T) packed in panels of 16 output columns: [N/16][K][16], zero padded.
struct PackedF32 {
    int N = 0, K = 0;
    std::vector<float> p;
    void pack(const float *W, int N, int K);
};
// C[M][N] = A[M][K] W^T + bias (bias may be null). Threads split the work.
// lda: row stride of A in floats (default K).
void sgemm(const float *A, int M, const PackedF32 &W, const float *bias, float *C, ThreadPool *pool, int nth, int lda = 0);
// Single-threaded C[M][N] = A[M][K] B[K][N] with B read in place (row stride ldb, N a multiple of
// 16): each output is one fma chain over k = 0..K-1 from +0, as in sgemm, so the same products
// in the same order give the same bits. zpad: the chain had that many more steps of +0 * +0
// (sgemm's zero padding along K), which only turns a -0 sum into +0.
void sgemm_nopack(const float *A, int lda, int M, const float *B, int ldb, int N, int K, float *C, int ldc, bool zpad = false);


// Same panel layout with fp16 weights (f32 accumulation): half the bytes per weight.
struct PackedF16 {
    int N = 0, K = 0;
    std::vector<_Float16> p;
    void pack(const float *W, int N, int K);
};
void sgemm_f16(const float *A, int M, const PackedF16 &W, const float *bias, float *C, ThreadPool *pool, int nth, int lda = 0);

// Vectorized elementwise math (exp: cephes-style polynomial).
void silu_inplace(float *x, size_t n);
void sigmoid_inplace(float *x, size_t n);
// x[i] = exp(x[i] - mx), returns the sum (softmax numerator)
float exp_sub_sum(float *x, size_t n, float mx);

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
// C[M][N] = A W^T with A quantized to Q8_0 per 32 (as GGML's q8_0 x q8_0 dot).
void gemm_q8(const Q8Act &A, const Q8Mat &W, float *C, ThreadPool *pool, int nth);

// int8 x int8 GEMM with int32 accumulation over blocks of KB values along K: weights have one
// scale per (column, block), activations one per (token, block). Weights in panels of 8 columns,
// [N/8][K/4][2][16] (16 bytes = 4 columns x 4 k); activations in groups of 8 tokens, the same
// shape, so a tile of 8 tokens x 8 columns is 16 sdot per 4 k. KB = K: per-column/per-token.
struct I8Mat {
    int N = 0, K = 0, KB = 0;
    std::vector<int8_t> w;
    std::vector<float> s;       // [K/KB][N]
    void quantize(const float *W, int N, int K, int KB);
};
struct I8Act {
    int M = 0, Mp = 0, K = 0, KB = 0;
    std::vector<int8_t> a;
    std::vector<float> s;       // [K/KB][Mp]
    // Rows are split over the pool's threads; padding rows M..Mp-1 are zero.
    void quantize(const float *x, int M, int K, int KB, ThreadPool *pool = nullptr, int nth = 1);
    // The same in parts, for a caller that makes the rows itself: prepare() sizes the buffers and
    // zeroes the padding rows, then quantize_row(x, r) for each row r < M (rows from any thread).
    void prepare(int M, int K, int KB);
    void quantize_row(const float *x, int r);
};
// silu: C = silu(A W^T + bias), the same values as silu_inplace over the rows of C afterwards.
void gemm_i8(const I8Act &A, const I8Mat &W, const float *bias, float *C, ThreadPool *pool, int nth, bool silu = false);

}  // namespace stt
