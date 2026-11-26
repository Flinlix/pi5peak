// Gemma 4 E2B MTP drafter ("assistant"): 4 small layers (hidden 256) that read the target's
// KV (layer 13 for sliding, 14 for full attention) and its last hidden state, and propose the
// next tokens. Its LM head is the centroid head (top 64 of 2048 clusters -> 8192 candidates,
// 0011), so a draft step reads about 13.5 MB of Q8 weights (11.3 MB of layers, projections and
// centroids, 2.2 MB of candidate rows) plus the target KV, instead of about 71 MB for a dense head.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "kernels.h"

namespace g4 {
class Model;
class ThreadPool;
class WeightFile;
class WeightWriter;

class Drafter {
public:
    // safetensors of google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant
    Drafter(const std::string &safetensors_path, const Model &target);
    Drafter(const WeightFile &w, const Model &target);  // tensors "mtp.*" of a .g4w
    void save(WeightWriter &w) const;
    static bool present(const WeightFile &w);
    // run steps on nth threads of pool (default: single-threaded)
    void set_threads(ThreadPool *pool, int nth) { pool_ = pool; nth_ = nth; }
    ~Drafter();
    // One draft step: last token t at position pos0 (not yet in the target KV), h = hidden
    // state [1536] (target post-norm, or the previous step's h_out). Returns the draft token
    // and writes the next h to h_out.
    // *conf (optional) gets the draft's softmax probability among the head's candidates.
    // *topk (optional) gets the k most probable candidates, (probability, token), best first
    // (for tree drafting; the first is the returned token).
    int32_t step(int32_t t, const float *h, int pos0, float *h_out, float *conf = nullptr,
                 std::vector<std::pair<float, int32_t>> *topk = nullptr, int k = 0);

private:
    struct Layer {
        Q8Mat wq, wo, wgate, wup, wdown;
        std::vector<float> attn_norm, q_norm, post_attn_norm, ffn_norm, post_ffw_norm;
        float scale;
        int hd;
    };
    const Model &target_;
    std::vector<std::vector<uint8_t>> bufs_;
    Q8Mat pre_, post_, centroids_, embed_;
    std::vector<int32_t> ordering_;
    std::vector<float> norm_;
    void init_scratch();
    Layer L_[4];
    // scratch
    std::vector<float> x_, z_, hn_, q_, att_, tmp_, g_, u_, sc_, cl_, cand_;
    std::vector<int8_t> aq_;
    std::vector<float> ad_, ad8_;
    ActQ act_;
    ThreadPool *pool_ = nullptr; int nth_ = 1;
    std::vector<float> part_o_, part_ml_, rope_s_, rope_f_;
    std::vector<std::vector<float>> tsc_;
    std::vector<std::pair<float, int32_t>> tbest_;
};

}  // namespace g4
