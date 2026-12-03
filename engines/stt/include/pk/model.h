// parakeet-tdt-0.6b-v3: mel front end, FastConformer encoder (24 layers), TDT decoder.
// See docs/reference/parakeet-tdt-0.6b-v3-architecture.md.
#pragma once
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "pk/kernels.h"

namespace common { class ThreadPool; }

namespace stt {

class TorchCkpt;

constexpr int kMel = 128;
constexpr int kHop = 160;
constexpr int kD = 1024;
constexpr int kHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kLayers = 24;
constexpr int kFF = 4096;
constexpr int kSubC = 256;
constexpr int kPred = 640;
constexpr int kVocab = 8192;   // tokens 0..8191; blank = 8192
constexpr int kBlank = 8192;
constexpr int kJoint = 8198;   // 8192 tokens + blank + 5 durations
constexpr int kConvK = 9;
constexpr int kPosMax = 750;    // largest |i - k| in the position table: 751 encoder frames (60 s)

struct Ctx { common::ThreadPool *pool = nullptr; int nth = 1; };

// Profiling for the pk CLI (STT_PROF), not for library users: per-stage time in ms,
// accumulated while g_prof_on is set; see prof_report(). Process-wide and not thread safe.
enum ProfStage { P_SUB, P_LN, P_FF, P_QKV, P_ATT, P_OUT, P_CONVPW, P_CONVDW, P_MEL, P_LSTM, P_JOINT, P_N };
extern bool g_prof_on;
extern double g_prof[P_N];
void prof_report();

// I8 (the default, decisions 0002/0003): int8 with one scale per block of i8_block values along
// K (gemm_i8); the block size is part of the weight file name. F16, Q8 and Q8W are measured
// alternatives kept for the CLI's comparisons; Q8W (q8-rounded weights kept in f32) only
// isolates the weight rounding error and is never faster.
enum class Prec { F32, F16, Q8, Q8W, I8 };

struct Lin {
    int N = 0, K = 0;
    Prec prec = Prec::F32;
    PackedF32 f;
    PackedF16 h;
    Q8Mat q;
    I8Mat i8;
    std::vector<float> b;
    // i8_block: the I8 scale block along K (0 or one that does not divide K: whole rows).
    void set(const std::vector<float> &W, int N, int K, const std::vector<float> *bias, Prec p = Prec::F32, int i8_block = 0);
    void apply(const float *x, int M, float *y, const Ctx &c) const;
    // I8 with no padding columns: the input can be quantized by the caller (apply_q).
    bool fused_i8() const { return prec == Prec::I8 && i8.N == N; }
    // y = a W^T + b, a quantized (fused_i8); silu: y = silu(a W^T + b)
    void apply_q(const I8Act &a, float *y, const Ctx &c, bool silu = false) const;
};

struct LayerW {
    std::vector<float> ln_ff1_w, ln_ff1_b, ln_att_w, ln_att_b, ln_conv_w, ln_conv_b, ln_ff2_w, ln_ff2_b, ln_out_w, ln_out_b;
    Lin ff1_1, ff1_2, ff2_1, ff2_2;    // linear2 weights pre-scaled by 0.5
    Lin qkv, out, pos;                // qkv: [3072][1024]; pos: only until the position table is built
    std::vector<float> pos_u, pos_v;   // [8][128]
    Lin pw1, pw2;
    std::vector<float> dw_w, dw_b;     // depthwise [1024][9] with BatchNorm folded in, bias [1024]
    std::vector<float> dw_wt;          // the same, transposed [9][1024]
};

struct Weights {
    std::vector<float> fb;             // [128][257] mel filterbank
    std::vector<float> window;         // [400]
    // subsampling
    std::vector<float> c0_w, c0_b;     // [256][3][3], [256]
    std::vector<float> c2_w, c2_b, c5_w, c5_b;  // depthwise [256][9]
    Lin c3, c6;                        // pointwise 256 -> 256
    Lin sub_out;                       // 4096 -> 1024 (input index c*16 + f)
    LayerW L[kLayers];
    // decoder
    std::vector<float> embed;          // [8193][640]
    Lin lstm[2];                       // [2560][1280] = [W_ih | W_hh], summed bias; gates i, f, g, o
    Lin j_enc, j_pred, j_out;          // decoder linears: f32 / int8 with an f32 / int8 encoder, else f16
    std::vector<float> pos_tab[kLayers];  // [2*kPosMax + 1][1024]: row r + kPosMax = linear_pos(pe(r)), r = i - k
    void build_pos_tables(Ctx c);       // at conversion (load from the checkpoint); stored in the weight file
    // enc: precision of the encoder's large linears (conformer layers); the rest stays f32.
    // i8_block: the int8 scale block along K when enc is I8 (RecognizerConfig::i8_block).
    void load(const TorchCkpt &c, Prec enc = Prec::F32, int i8_block = 256);
    // Pre-converted weight file (kernel layouts), written once and loaded without conversion.
    void save(const std::string &path) const;
    void load_file(const std::string &path);   // then derive(), once the sizes are known to be right
    void derive();                     // the layouts made from what is stored
    uint64_t shape = 0;                // load_file: a hash of every size in the file (Recognizer checks it)
    template <class Ar> void serialize(Ar &ar);
};

// Log-mel features (before normalization) for audio, frames m = 0..M-1, M = N/160 + 1.
void mel_frames(const Weights &w, const float *x, int n, std::vector<float> &out /*[M][128]*/);
// Per-bin normalization over the first L frames (unbiased std, eps on the std); frames >= L zeroed.
void normalize_features(std::vector<float> &f, int M, int L);

struct Cancelled : std::runtime_error { Cancelled() : std::runtime_error("cancelled") {} };

class Encoder {
public:
    Encoder(const Weights &w, Ctx c) : w_(w), c_(c) {}
    // One forward at a time (as the pool): the work buffers are the encoder's own, allocated once
    // and reused without zeroing (every element is written before it is read).
    // feats [M][128] (normalized) -> encoder output [T][1024], T = ceil(M/8), at most 751 (60 s).
    // A set cancel flag ends it between layers with Cancelled.
    void forward(const float *feats, int M, std::vector<float> &out, int &T, const std::atomic<bool> *cancel = nullptr) const;
    // Subsampling: the T encoder frames from features rows [0, M) (rows >= M are zero padding).
    void subsample(const float *feats, int M, float *out /*[T][1024]*/) const;
    // The 24 conformer layers over n frames (x [n][1024], in place).
    void layers(float *x, int n, const std::atomic<bool> *cancel = nullptr) const;
private:
    void layer(int l, float *x, int n) const;
    void release_scratch(int n) const;   // frees the work buffers after an utterance over 30 s
    const Weights &w_;
    Ctx c_;
    mutable std::vector<float> s1_, d2_, s2_, d3_, s3_, flat_, sub_wt_;   // subsampling (s1_: rings of conv0 rows)
    mutable std::vector<float> h_, f_, y_, qkv_, att_, a_, g_, d_;   // one conformer layer
    mutable I8Act qa_;                                              // a linear's input, quantized as it is made
};

// The prediction network's state after a token: LSTM (h, c) of both layers and j_pred(top h).
struct PredState { float h[2 * kPred], c[2 * kPred], gproj[kPred]; };

// Greedy TDT decoding state, so decoding can continue as frames are committed.
struct TdtState {
    float h[2 * kPred] = {0}, c[2 * kPred] = {0}, hn[2 * kPred], cn[2 * kPred], gproj[kPred];
    int t = 0, emitted = 0;
    bool started = false;
    std::vector<int> tokens;
    std::vector<PredState> states;   // states[k]: after tokens[0..k]
    bool cached = true;              // tokens so far are a prefix of the decoder's last decode
};

class Decoder {
public:
    Decoder(const Weights &w, Ctx c) : w_(w), c_(c) {}
    // Offline: all `valid` frames of enc [T][1024].
    std::vector<int> greedy(const float *enc, int valid) const;
    // Project encoder frames for the joint: fproj [n][640].
    void project(const float *enc, int n, float *fproj) const;
    // Continue decoding while st.t < end; fproj row r is frame r.
    void run(TdtState &st, const float *fproj, int end) const;
private:
    void lstm(int token, const float *h0, const float *c0, float *h1, float *c1) const;
    void predict(int token, const float *h0, const float *c0, PredState &out) const;
    const Weights &w_;
    Ctx c_;
    // The prediction states of the last greedy() and of the start symbol. A state depends on
    // the tokens alone (never on the audio), so a decode whose tokens agree with the last one
    // (the final after a partial) takes them from here: the same values, bit for bit. One
    // decode at a time (as the pool).
    mutable bool start_ok_ = false;
    mutable PredState start_;
    mutable std::vector<int> cache_tok_;
    mutable std::vector<PredState> cache_st_;
};

}  // namespace stt
