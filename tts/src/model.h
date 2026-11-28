// Phonon 40m (and 31M, the same with 6 flow layers): flow-LM transformer + LSD flow head + Mimi
// decoder (see docs/phonon-40m-architecture.md).
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels.h"

namespace p40 {

class SafeTensors;
class ThreadPool;

constexpr int kD = 512;        // model width (flow LM and Mimi)
constexpr int kHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kMaxFlowLayers = 9;  // 40m: 9 flow layers, 31M: 6 (Weights::flow_layers)
constexpr int kFF = 2048;
constexpr int kLatent = 32;
constexpr int kVoiceRows = 125;
constexpr int kHeadBlocks = 6;
constexpr int kMimiLayers = 2;
constexpr int kMimiContext = 250;
constexpr int kFrameSamples = 1920;  // 80 ms at 24 kHz
constexpr int kSampleRate = 24000;

// Threads for the kernels: nth, or the shared count behind dyn (Synth::set_threads) if set.
struct Ctx {
    ThreadPool *pool = nullptr;
    int nth = 1;
    const std::atomic<int> *dyn = nullptr;
    int n() const { return dyn ? dyn->load(std::memory_order_relaxed) : nth; }
};

// A linear layer y = x W^T + b, stored as packed f32 or as Q8_0 (activations quantized per 32).
struct Lin {
    int N = 0, K = 0;
    bool q8 = false;
    PackedF32 f;
    Q8Mat q;
    std::vector<float> b;
    void set(const std::vector<float> &W, int N, int K, const float *bias, bool q8);
    void apply(const float *x, int M, float *y, const Ctx &c) const;
};

struct FlowLayerW { std::vector<float> n1w, n1b, n2w, n2b; Lin in_proj, out_proj, lin1, lin2; };
struct MimiLayerW { std::vector<float> n1w, n1b, n2w, n2b, ls1, ls2; Lin in_proj, out_proj, lin1, lin2; };
// Causal stride-1 conv as GEMM over a time-major sliding window: weights [cout][k][cin].
struct ConvW { int cout = 0, cin = 0, k = 0; PackedF32 p; std::vector<float> b, w_raw; };
// Transposed conv (k = 2s) as GEMM: Z[t][(j, o)] = x[t] . W[:, o, j], then overlap-add.
struct ConvTrW { int cout = 0, cin = 0, k = 0, s = 0; PackedF32 p; std::vector<float> b; };

struct Weights {
    // flow LM
    std::vector<float> text_emb;      // [4001][512]
    std::vector<float> input_linear;  // [512][32]
    std::vector<float> bos, emb_mean, emb_std;  // [32]
    std::vector<float> spk_proj;      // [512][512]
    std::vector<float> cond;          // [512] summed conditioner vector
    FlowLayerW L[kMaxFlowLayers];
    int flow_layers = kMaxFlowLayers;   // the checkpoint's
    std::vector<float> out_norm_w, out_norm_b, out_eos_w;
    float out_eos_b = 0;
    // flow head (fp16 weights: exact for the bf16 checkpoint)
    std::vector<float> t_emb;         // [512]
    F16Mat cond_embed, in_proj, ada_all, mlp0[kHeadBlocks], mlp2[kHeadBlocks], final_lin;
    std::vector<float> cond_embed_b, in_proj_b, ada_all_b, mlp0_b[kHeadBlocks], mlp2_b[kHeadBlocks], final_b;
    std::vector<float> ln_w[kHeadBlocks], ln_b[kHeadBlocks];
    // Mimi decoder
    std::vector<float> q_proj;        // [512][32]
    std::vector<float> upsample;      // [512][32] depthwise convtr kernel
    MimiLayerW M[kMimiLayers];
    ConvW c0, r1a, r1b, r2a, r2b, r3a, r3b, cout;
    ConvTrW up1, up2, up3;

    void load(const SafeTensors &st, float duration_delta, bool flow_q8);
    // Mimi's layers that run on 16 rows (transformer, first conv, first upsampler) with bf16
    // weights: half their bytes, not exact (an option for the owner, off by default)
    void mimi_to_bf16();
    // Pre-converted weight file (kernel layouts): write once, then load without any conversion.
    void save(const std::string &path) const;
    void load_file(const std::string &path);
    template <class Ar> void serialize(Ar &ar);
    bool flow_q8 = true;
    float duration_delta = 0;
    // the checkpoint a weight file was converted from: its size and a hash of samples of its bytes
    // (Synth converts it again when they differ, as when a language's model is replaced)
    uint64_t source_size = 0, source_hash = 0;
};

// The flow LM's keys and values: per layer [cap][512] (keys rotated), rows [0, len) made. The
// rows beyond len are not initialized (attention reads only rows that were written).
struct FlowState {
    float *K[kMaxFlowLayers] = {}, *V[kMaxFlowLayers] = {};
    int len = 0, cap = 0;
    // room for n rows; a larger block keeps rows [0, len) (a copy only when it grows)
    void reserve(int n, int layers);
private:
    std::unique_ptr<float[]> mem_;
};

class FlowLM {
public:
    FlowLM(const Weights &w, Ctx c) : w_(w), c_(c) {}
    void forward(FlowState &st, const float *x, int T, float *out) const;
    void prime_voice(FlowState &st, const float *speaker_wavs /*[512][125]*/) const;
    void prefill_text(FlowState &st, const std::vector<int32_t> &ids) const;
    void step(FlowState &st, const float *latent, float *h) const;
    // n_ids text tokens and then the inputs of n_frames frames (BOS, then latents[0 .. n_frames-2])
    // in one pass: the state prefill_text(ids) and n_frames step()s with those inputs leave, and
    // h the last step's output (each row's arithmetic does not depend on the rows beside it), at
    // the cost of one batched forward
    void prefill_text_frames(FlowState &st, const int32_t *ids, int n_ids, const float *latents, int n_frames, float *h) const;
private:
    void frame_input(const float *latent, float *x) const;   // a step's input row (BOS if latent is null)
    const Weights &w_;
    Ctx c_;
};

class FlowHead {
public:
    FlowHead(const Weights &w, Ctx c) : w_(w), c_(c) {}
    float sample(const float *h, const float *z, float *latent) const;  // returns the EOS logit
private:
    const Weights &w_;
    Ctx c_;
};

// Streaming Mimi decoder: one latent -> 1920 samples. State is reset per chunk.
class Mimi {
public:
    Mimi(const Weights &w, Ctx c);
    // the state of a new chunk: the decoder's history zero (its other buffers are written
    // before they are read)
    void reset();
    void decode(const float *latent, float *pcm /*[1920]*/);
private:
    struct ConvBuf { std::vector<float> buf; int H = 0, C = 0; };   // [H history + T][C]
    void conv(const ConvW &cw, ConvBuf &cb, int T, float *y);
    void convtr(const ConvTrW &cw, std::vector<float> &tail, const float *x, int T, float *y);
    // fn(a, b) on parts of [0, n) (aligned to align) on the threads, or on [0, n) alone
    template <class F> void par(int n, int align, F fn);
    const Weights &w_;
    Ctx c_;
    std::vector<float> up_tail_;                           // [16][512]
    std::vector<float> Kc_[kMimiLayers], Vc_[kMimiLayers];  // ring [512][512]
    long pos_ = 0;
    bool alloc_ = false;                                   // the buffers exist (the first reset)
    ConvBuf b0_, b1_, b2_, b3_, bo_;
    std::vector<float> t1_, t2_, t3_;                      // convtr tails [k-s][cout]
    std::vector<float> tail_;                              // a convtr's new tail
    std::vector<float> x_, h_, qkv_, a_, f_, z0_, z1_, z2_, z3_, m_, r_, Z_;
};

}  // namespace p40
