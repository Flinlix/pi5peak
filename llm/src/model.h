// Gemma 4 E2B text model, specialized: fixed shapes, Q4 weights repacked for sdot,
// KV for the 15 KV-owning layers only, and "fast prefill" (layers 15-34 run only for
// rows whose logits are needed).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <atomic>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kernels.h"

namespace g4 {
class Gguf;
class ThreadPool;
class WeightFile;
class WeightWriter;

constexpr int kEmbd = 1536, kLayers = 35, kHeads = 8, kPle = 256, kVocab = 262144;
constexpr int kKvLayers = 15, kSwa = 512;
constexpr int kMaxOut = 8;  // max rows with logits per forward (speculative verify)
inline bool is_full(int l) { return (l + 1) % 5 == 0; }
inline int head_dim(int l) { return is_full(l) ? 512 : 256; }
inline int ffn_dim(int l) { return l < kKvLayers ? 6144 : 12288; }
inline int kv_source(int l) { return l < kKvLayers ? l : (is_full(l) ? 14 : 13); }

struct LayerW {
    Q4Mat wqkv;   // q (8*hd) [+ k (hd) + v (hd) for l < 15] rows
    Q4Mat wo, wgate, wup, wdown, winp_gate, wproj;
    const float *attn_norm, *q_norm, *k_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm, *post_norm;
    float out_scale;
};

struct ModelOptions {
    int ctx = 4096;          // KV capacity in tokens
    int max_batch = 128;     // tokens per forward chunk
    int screen_k = 128;      // LM head: candidates kept by the screen and rescored exactly (Q8)
    int screen_bits = 2;     // 2: 2-bit screen (126 MB/token), 4: 4-bit screen (226 MB/token)
    bool exact_head = false; // compute the full Q8 LM head (validation)
    int gemv_threads = 0;    // single-token weight GEMVs on this many threads (0 = all)
    int ple_cache = 512;     // tokens whose PLE inputs (35 KB each, a function of the token id) are kept
    const int32_t *ppl_targets = nullptr;  // evaluation: per output row, the token whose log-prob to compute (full head)
    float *ppl_logprobs = nullptr;
};

struct Candidates {
    std::vector<std::pair<float, int32_t>> top;  // (softcapped logit, token) sorted desc
};

class Model {
public:
    // path: a .gguf (converted at load) or the engine's own .g4w (mmapped, no conversion)
    Model(const std::string &path, ThreadPool &pool, const ModelOptions &opt);
    // Add every tensor to a weight file being written (keep this model alive until written).
    void save(WeightWriter &w) const;
    const WeightFile *weight_file() const { return wf_.get(); }
    ~Model();
    // Process tokens at positions pos0.. (writes KV). The last n_out tokens go through all
    // layers and their candidates are returned in out[0..n_out). n_out = 0: KV only, and only
    // the 15 KV-owning layers run. With `abort`, it is read at every layer's end: when set, the
    // pass stops there and returns false (KV rows from pos0 on are then partly written, as after
    // rejected drafts: rewritten before they are read; hidden() and out are not valid).
    // more (optional, n_out > 1): the LM head screens row 0 first and calls more(out[0]) on the
    // calling thread; only if it returns true are rows 1.. screened (else their candidates are
    // empty). Every row's candidates are bitwise those of a single pass.
    using MoreRows = std::function<bool(const Candidates &)>;
    bool forward(const int32_t *toks, int n, int pos0, int n_out, Candidates *out, int nth, const MoreRows *more = nullptr, const std::atomic<bool> *abort = nullptr);
    // Remove cache positions [a, b) of n used; later rows move down by b-a, K re-rotated.
    void kv_remove(int a, int b, int n);
    // post-final-norm hidden state of output row r of the last forward (MTP input)
    const float *hidden(int r) const { return hfinal_.data() + (size_t)r * kEmbd; }
    const uint16_t *kv_k(int l) const { return K_[l]; }
    const uint16_t *kv_v(int l) const { return V_[l]; }
    uint16_t *kv_k_mut(int l) { return K_[l]; }
    uint16_t *kv_v_mut(int l) { return V_[l]; }
    const Q8Mat &tok_embd() const { return tok_embd_; }
    ThreadPool &pool() { return pool_; }
    int ctx() const { return opt_.ctx; }
    ModelOptions &options() { return opt_; }

private:
    bool forward_chunk(const int32_t *toks, int n, int pos0, int n_out, Candidates *out, int nth, const MoreRows *more, const std::atomic<bool> *abort);
    bool more_rows_ = false;
    void load(const Gguf &g);
    void attention(int l, int t0, int nt, int pos0, int tid, int nth);
    void print_profile();
    void load(const WeightFile &w);
    void init_rope();
    std::unique_ptr<WeightFile> wf_;
    bool owns_ = true;
    ThreadPool &pool_;
    ModelOptions opt_;
    std::unique_ptr<Gguf> gguf_;
    LayerW L_[kLayers];
    Q8Mat tok_embd_;          // also the exact LM head
    Q4Mat lm_screen_;         // 4-bit copy of the LM head for screening
    Q2Mat lm_screen2_;        // 2-bit copy (smaller, still exact after rescoring)
    const uint8_t *ple_tok_ = nullptr;   // per_layer_token_embd Q4_0 rows of 8960
    Q8Mat ple_proj_;          // per_layer_model_proj as Q8_0 (from BF16)
    std::vector<uint8_t> ple_proj_buf_;
    const float *ple_norm_ = nullptr, *out_norm_ = nullptr;
    std::vector<float> inv_freq_swa_, inv_freq_full_;
    // KV cache, fp16, linear by position
    uint16_t *K_[kKvLayers] = {}, *V_[kKvLayers] = {};  // calloc: pages are mapped lazily
    // scratch
    struct Scratch;
    std::unique_ptr<Scratch> s_;
    std::vector<float> hfinal_;
    // the PLE inputs of a token (35 x 256 floats) depend on its id only: kept for the last ones
    int ple_cap_ = 0;
    std::vector<float> ple_rows_;
    std::vector<int32_t> ple_tok_of_;
    std::vector<uint64_t> ple_used_;
    std::unordered_map<int32_t, int> ple_slot_;
    uint64_t ple_clock_ = 0;
    long ple_hits_ = 0, ple_misses_ = 0;
};

}  // namespace g4
