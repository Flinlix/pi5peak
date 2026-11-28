// Text -> streamed 24 kHz PCM, sentence chunk by chunk, as the reference `Synth::stream` does.
// The text preparation and chunking (prepare_text_prompt, frame_budget, Synth::chunks) are a port
// of xn-ptts (https://github.com/gradium-ai/xn-ptts, `ptts/src/tts_model.rs` and `plan.rs`),
// which is MIT OR Apache-2.0; the port is used under the Apache License 2.0 (NOTICE).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "model.h"

namespace p40 {

class SafeTensors;
class Tokenizer;
class ThreadPool;

struct Chunk {
    std::string text;                 // normalized, before prepare_text_prompt
    std::vector<int32_t> tokens;
    int frames_after_eos = 1;
    int frame_budget = 0;
};

// prepare_text_prompt (tts_model.rs:623): collapse whitespace, capitalize, end with a full stop.
std::string prepare_text_prompt(const std::string &text, int *frames_after_eos);
int frame_budget(int n_tokens);

// Noise for the flow head: N(0, temperature) per value, or replayed values (used verbatim).
class Noise {
public:
    explicit Noise(float temperature = 0.3f, uint64_t seed = 4242424242424242ull);
    void replay(std::vector<float> values) { replay_ = std::move(values); ri_ = 0; }
    void fill(float *z, int n);
    const std::vector<float> &drawn() const { return drawn_; }
    bool record = false;
private:
    float sigma_;
    std::mt19937_64 rng_;
    std::normal_distribution<double> nd_{0.0, 1.0};
    std::vector<float> replay_; size_t ri_ = 0;
    std::vector<float> drawn_;
};

struct SynthStats {
    double t_first_audio_ms = -1;     // from the start of synthesize() to the first PCM block
    int frames = 0;
    int chunks = 0;
    double ms_prefill = 0, ms_lm = 0, ms_head = 0, ms_mimi = 0;  // totals per phase
};

class Synth;

// The state an utterance works in: its flow-LM cache and its Mimi decoder. The Synth keeps them
// and lends one to each utterance, so their memory is allocated once, not per sentence.
struct UttState {
    UttState(const Weights &w, Ctx c) : mimi(w, c) {}
    FlowState st;
    Mimi mimi;
    int voice = -1;   // the voice whose primed rows st holds in [0, kVoiceRows) (Synth::voice_id_)
};

// One text being spoken, frame by frame: next() produces the next 80 ms (1920 samples) or 0 when
// the text is done. Has its own flow-LM cache and Mimi state (an UttState the Synth lends it
// until it ends), so several may exist at once; they share the Synth's weights and threads and
// must not run at once, and none may outlive the Synth.
class Utterance {
public:
    int next(float *pcm /*[1920]*/);
    // Incremental text (an utterance from Synth::start_partial): the text grew (normalized, the
    // whole text so far). The frames made so far stay, the flow state from the first changed
    // text token on is made again (that text, then those frames, in one batched pass that also
    // makes the next frame's step; exact), and the next frame continues from them; the decoder
    // state is kept, so the audio has no seam. final: the text is complete (it gets its full
    // stop and the end-of-speech policy; before, the model's end-of-speech signal is ignored).
    // Costs about 1.5 ms per frame made on one core (decision 0005).
    void extend(const std::string &text, bool final);
    ~Utterance();
    SynthStats stats;
private:
    friend class Synth;
    Utterance(const Synth &s, std::vector<Chunk> ch, Noise &noise);
    bool begin_chunk();
    bool partial_ = false;              // the text is still incomplete (start_partial)
    std::vector<float> made_;           // the latents made so far (partial utterances)
    const Synth &s_;
    std::vector<Chunk> chunks_;
    Noise &noise_;
    std::unique_ptr<UttState> us_;      // lent by the Synth until the utterance ends
    FlowState &st_;
    Mimi &mimi_;
    size_t ci_ = 0;
    bool in_chunk_ = false, have_latent_ = false;
    int countdown_ = -1, fade_n_ = 0, frame_ = 0;
    float latent_[kLatent];
    float h_[kD];                       // the next step's output, made by begin_chunk() or extend() (have_h_)
    bool have_h_ = false;
};

class Synth {
public:
    std::unique_ptr<Utterance> start(const std::string &text, Noise &noise) const;
    // An utterance of text that is not complete yet (normalized; no full stop added): extend()
    // it as the text grows (speech that starts before its sentence is complete, decision 0005).
    std::unique_ptr<Utterance> start_partial(const std::string &text, Noise &noise) const;
    // first_cpu: the pool's worker threads run on cores first_cpu + 1.. (the caller is thread 0,
    // not pinned here); a negative first_cpu leaves the workers unpinned
    // mimi_bf16: Mimi's 16-row layers with bf16 weights (not exact, off by default; faster on 4
    // threads and beside a loaded DRAM, slower on one idle core: decision 0014)
    Synth(const std::string &model_dir, int threads = 4, bool flow_q8 = true, float duration_delta = 0.f, int first_cpu = 0,
          bool mimi_bf16 = false);
    ~Synth();
    void set_voice(const std::string &voice_safetensors);
    // Threads used from now on, 1..the pool's size, until the next call (another thread may
    // change it between frames).
    void set_threads(int n);
    int pool_threads() const { return pool_threads_; }
    // The pool's idle workers sleep at once (another engine runs next on their cores).
    void park();
    // Normalizer applied to the whole text before splitting (identity if unset).
    std::function<std::string(const std::string &)> normalize;
    std::vector<Chunk> chunks(const std::string &text) const;
    // Synthesize; on_pcm receives each block (1920 samples per frame). Returns when done or when
    // cancel becomes true (checked every frame).
    SynthStats synthesize(const std::string &text, Noise &noise,
                          const std::function<void(const float *, int)> &on_pcm,
                          const std::atomic<bool> *cancel = nullptr);
    const Tokenizer &tokenizer() const { return *tok_; }

private:
    std::unique_ptr<ThreadPool> pool_;
    std::unique_ptr<Tokenizer> tok_;
    Weights w_;
    std::unique_ptr<FlowLM> lm_;
    std::unique_ptr<FlowHead> head_;
    Ctx ctx_;
    std::atomic<int> threads_now_{1};
    int pool_threads_ = 1;
    friend class Utterance;
    FlowState voice_;                 // primed voice prefix (125 rows)
    bool have_voice_ = false;
    int voice_id_ = 0;                // counts set_voice calls
    std::unique_ptr<UttState> take_state() const;
    void give_state(std::unique_ptr<UttState> st) const;
    mutable std::mutex states_mu_;
    mutable std::vector<std::unique_ptr<UttState>> states_;   // the states no utterance has
};

void write_wav(const std::string &path, const std::vector<float> &pcm, int rate);

}  // namespace p40
