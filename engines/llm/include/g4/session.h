// A live conversation with Gemma 4 E2B: the KV cache holds the template's render of the
// conversation, only new tokens are decoded, the text up to the next question is decoded
// ahead after each reply, partial user text (streaming STT) can be prefilled while the user
// speaks, replies can be cancelled within one token and truncated to what was spoken.
#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "g4/model.h"
#include "g4/tools.h"

namespace g4 {
class Tokenizer;
class ThreadPool;
class Gguf;
class Drafter;
class WeightWriter;

struct SessionConfig {
    std::string model_path;
    int ctx = 4096;
    int threads_batch = 4;   // prefill
    int threads_decode = 3;  // single-token decode: weight GEMVs on gemv_threads, the rest (attention, LM screen) on all
    int gemv_threads = 2;    // memory-bound GEMVs: 2 threads saturate DRAM on the Pi 5
    int max_reply_tokens = 256;
    float temperature = 0.f; // 0 = greedy
    int top_k = 64;
    float top_p = 0.95f;
    uint64_t seed = 1234;
    int evict_at = 0;        // tokens; 0 = max(ctx / 2, ctx - 1024)
    std::string drafter_path;  // MTP assistant safetensors (gguf model only); a .g4w carries its own
    bool use_mtp = true;       // use the drafter when one is available
    std::string kv_cache_dir;  // system-prompt KV snapshots; empty = $HOME/.cache/g4, "-" = off (kept at 128 MB, least recently used dropped)
    bool mlock = false;        // lock the hot weights in RAM (needs RLIMIT_MEMLOCK, e.g. LimitMEMLOCK=infinity)
    int spec_k_max = 3;      // max drafted tokens per step
    float spec_p_min = 0.5f; // stop drafting below this drafter confidence
    bool stale_drafts = true;     // a speculative reply to another text is verified as drafts for the new one
    int threads_verify = 4;
    int threads_draft = 3;    // drafter steps (small, latency bound)
    int first_cpu = 0;        // the pool's threads run on cores first_cpu.. (the caller on first_cpu)
    int spec_threads = 0;     // cap for work done while the user speaks (partial prefill, speculation); 0 = no cap (leave cores to an STT on the same Pi)
};

// ToolCall: the yield policy handed a call over; the turn waits for inject_tool_result().
enum class StopReason { EndOfTurn, TokenLimit, Interrupted, ContextFull, ToolCall };

struct ReplyStats {
    StopReason stop = StopReason::EndOfTurn;
    std::string text;
    int n_prefilled = 0;     // tokens decoded for the question (incl. template)
    int n_generated = 0;
    int n_evicted_exchanges = 0;
    int n_drafted = 0, n_accepted = 0;
    int n_delivered = 0;
    int n_spec_tokens = 0;   // tokens that were generated speculatively before the final text
    int n_stale_drafted = 0, n_stale_accepted = 0;  // stale speculative reply verified as drafts
    double t_prefill_ms = 0; // question handed over -> first token known
    double t_first_text_ms = 0;
    double t_first_sentence_ms = -1;
    int n_first_sentence_tokens = 0;
    double t_total_ms = 0;
    std::vector<ToolCall> tool_calls;   // every call of this reply (or continuation), with its status and result
};

// on_text(piece) is called for each piece of reply text as soon as it is known.
using TextCallback = std::function<void(const std::string &)>;

class Session {
public:
    explicit Session(const SessionConfig &cfg);
    ~Session();

    // Start a conversation (drops the old one). Decodes the system turn (with the tool
    // declarations) and the opening of the first user turn. An empty system prompt and no
    // tools write no system turn.
    void begin(const std::string &system_prompt, const std::vector<ToolSpec> &tools = {});
    // Tool policy for the following replies and speculation (default: refuse).
    void set_tool_options(const ToolOptions &o);
    // yield: the result of the oldest owed call (text or JSON; a JSON object with "error" is a
    // failure), then continue_reply() goes on with the same turn.
    // Cancelled while the result is decoded: continue_reply() ends the reply as interrupted, and the
    // rest of the result is decoded with the work ahead.
    void inject_tool_result(const std::string &call_id, const std::string &result, const std::atomic<bool> *cancel = nullptr);
    ReplyStats continue_reply(const TextCallback &on_text, const std::atomic<bool> *cancel = nullptr);
    bool tool_results_owed() const { return gen_.active && gen_.waiting; }
    // A system message between turns (context for the model), without a reply.
    void inject(const std::string &system_text, const std::atomic<bool> *cancel = nullptr);
    // Streaming STT: the user's utterance so far. Prefills what is stable.
    void user_partial(const std::string &text, const std::atomic<bool> *cancel = nullptr);
    // The final user text: decodes what is not yet decoded and streams the reply.
    ReplyStats reply(const std::string &text, const TextCallback &on_text, const std::atomic<bool> *cancel = nullptr);
    // Speculative pre-generation: answer `text` (a stable partial) into a buffer, up to
    // max_tokens or until should_stop() returns true (checked between steps). A later reply()
    // with the same text delivers the buffer at once and goes on. For any other text the buffer
    // is dropped, and with stale_drafts its tokens are verified as drafts for the new reply.
    bool speculate(const std::string &text, int max_tokens, const std::function<bool()> &should_stop);
    bool speculating() const { return gen_.active && gen_.spec; }
    bool speculation_finished() const { return gen_.active && gen_.spec && gen_.done; }
    int speculated_tokens() const { return (int)gen_.buffered.size(); }
    // the text of the speculative reply so far (a later reply() to the same text delivers it first)
    std::string speculated_text() const { std::string t; if (gen_.active && gen_.spec) for (auto &p : gen_.buffered) t += p; return t; }
    // Keep only the part of the last reply that reached the listener (a prefix of its text).
    // Tokens wholly inside keep_text stay. If text was cut, cut_mark (e.g. " …") follows the kept
    // part, so the model sees that the reply was interrupted (and does not copy a cut reply as a
    // whole answer). Then the turn is closed as the template writes it.
    void truncate_last_reply(const std::string &keep_text, const std::string &cut_mark = "");
    // Work left after a reply (decode ahead of the next question). Called by the owner when
    // idle; otherwise the next action does it first. Returns true if work was done.
    bool idle_work(const std::atomic<bool> *cancel = nullptr);

    int n_tokens() const { return (int)cache_.size(); }
    std::string cache_text() const;  // the cache as text (debugging)
    const Tokenizer &tokenizer() const { return *tok_; }
    const SessionConfig &config() const { return cfg_; }
    // Write model + drafter + tokenizer as one .g4w file (the fast-loading form).
    void save_weights(const std::string &path);
    bool has_drafter() const { return drafter_ != nullptr; }
    // Block until the hot weights are resident (and locked, if asked). Returns the wait in ms.
    double wait_warm();
    // The engine's idle workers sleep at once (another engine runs next on their cores).
    void park();
    bool warm_locked() const { return warm_locked_; }
    bool last_begin_from_snapshot() const { return last_begin_snapshot_; }

private:
    struct Gen {
        bool active = false, spec = false, done = false, has_content = false;
        // tools
        bool in_call = false, waiting = false, withhold = false, after_result = false, in_thought = false;
        bool resumable = false;   // yield: the result is written, continue_reply() is due
        int call_start = -1, calls_left = 0, unreadable_run = 0, last_tool_end = 0;
        std::string call_text;
        std::vector<ToolCall> owed;
        char last_out = 0;
        std::string user_text, utf8_hold;
        ReplyStats st;
        double t0 = 0;
        std::vector<int32_t> gen;
        std::vector<std::string> pieces, buffered;
        Candidates cand;
        std::vector<float> h;
        int32_t next = -1;
        int reply_start = 0;
    } gen_;
    bool gen_start(const std::string &utext, bool spec, const std::atomic<bool> *cancel, const std::vector<int32_t> &drafts = {}, const TextCallback &on_text = nullptr);
    int accept_drafts(const Candidates *vc, const std::vector<int32_t> &toks, int nd, int32_t &bonus, double u0 = -1);
    bool first_accepted(const Candidates &c0, int32_t d1, double u0) const;
    enum Emit { E_STOP, E_GO, E_CALL, E_PAUSE };
    Emit gen_emit(int32_t t, const TextCallback &on_text, const std::atomic<bool> *cancel);
    void handle_call(const std::atomic<bool> *cancel);
    void write_response(const std::string &name, const std::string &text, bool with_open, const std::atomic<bool> *cancel);
    void drop_open_call();
    void close_open_tool_turn();
    int32_t banned() const;
    bool gen_step(const TextCallback &on_text, const std::atomic<bool> *cancel);
    void deliver(const std::string &piece, const TextCallback &on_text);
    ReplyStats gen_finish();
    void gen_abort();
    void decode(const std::vector<int32_t> &toks, bool want_logits, Candidates *out, const std::atomic<bool> *cancel);
    void cut_to(int n);                 // drop cache tokens [n, end)
    int th(int n) const { return (speaking_ || (gen_.active && gen_.spec)) && cfg_.spec_threads > 0 ? std::min(n, cfg_.spec_threads) : n; }
    bool speaking_ = false;             // inside user_partial / speculate
    int sample(const Candidates &c);
    void distribution(const Candidates &c, std::vector<std::pair<double, int32_t>> &p) const;
    int32_t draw(const std::vector<std::pair<double, int32_t>> &p, int32_t exclude, int32_t exclude2 = -1);
    double uniform();
    void evict_if_needed(int room_needed);
    void flush_pending(const std::atomic<bool> *cancel);

    SessionConfig cfg_;
    std::vector<ToolSpec> tools_;
    ToolOptions tool_opts_;
    uint64_t id_rng_ = 0x9E3779B97F4A7C15ull;
    int last_reply_tool_end_ = 0;
    std::unique_ptr<ThreadPool> pool_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<Drafter> drafter_;
    std::unique_ptr<Gguf> vocab_gguf_;
    std::unique_ptr<Tokenizer> tok_;

    std::vector<int32_t> cache_;        // tokens whose KV is in the cache, positions 0..n-1
    std::vector<int32_t> pending_;      // tokens to decode ahead (closing of the last turn ...)
    int sys_end_ = 0;                   // end of system part (never evicted)
    struct Exchange { int start; };     // start position of each exchange (its user turn)
    std::vector<Exchange> exchanges_;
    int user_text_start_ = -1;          // position where the open user turn's text begins
    int last_reply_start_ = -1, last_reply_end_ = -1;  // tokens of the last reply in cache_
    std::vector<std::string> last_reply_pieces_;
    std::vector<int32_t> last_reply_gen_;
    uint64_t rng_;
    std::vector<int32_t> stale_;  // tokens of the last aborted speculation (drafts for the next one)
    std::thread prefault_;
    bool warm_locked_ = false;
    bool last_begin_snapshot_ = false;
    std::string snapshot_path(const std::vector<int32_t> &toks) const;
    bool load_snapshot(const std::vector<int32_t> &toks);
    void save_snapshot();
};

}  // namespace g4
