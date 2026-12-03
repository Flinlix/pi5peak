// The push-to-talk turn: STT while the button is held (partials, LLM partial prefill and
// speculation), and on release the final transcript, the streamed reply and its audio sentence
// by sentence, each spoken from its first words while it grows. A press at any moment
// drops playback, stops generation and synthesis, cuts the unheard reply from the LLM context
// and starts listening. See ../docs/history/plan.md and docs/decisions.
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "g4/session.h"
#include "pk/recognizer.h"
#include "pk/vad.h"
#include "p40/synth.h"
#include "sink.h"

namespace vp {

struct Config {
    // engines
    std::string stt_model = "../engines/stt/models/nemo";
    std::string llm_model = "../engines/llm/models/gemma4-e2b.g4w";
    std::string tts_models = "../engines/tts/models";   // one Phonon 40m checkpoint per language: <tts_models>/<language>
    std::string voice = "../engines/tts/models/voices/4Mn9VfG2wsLLEzi5.safetensors";
    std::string language = "de";        // the voice's language: de, en, fr, es or pt (its TTS model and normalization)
    std::string tts_normalize = "auto"; // text normalizer before TTS: "auto" (as `language`) or "none"
    // conversation
    std::string system_prompt;
    std::vector<g4::ToolSpec> tools;
    // registry: runner called on the pipeline thread; max_calls applies to registry and yield
    g4::ToolOptions tool_options;
    std::function<std::string(const g4::ToolCall &)> yield_handler;   // yield: returns the result
    int max_reply_tokens = 256;
    // an interrupted reply stays in the context as the heard part followed by this mark ("" for
    // none), so the model sees it as interrupted (decision 0006)
    std::string cut_mark = " …";
    // work while the button is held
    int partial_ms = 300;               // STT partial (exact re-encode) after this much new audio; 0: none
    // and not before the speculation on the last one had this long after its encode (0: no
    // such floor; decision 0024)
    int partial_gap_ms = 200;
    bool speculate = true;              // LLM prefill + speculative reply to each partial
    int spec_tokens = 48;
    int first_clause_words = 0;         // TTS may start at the first clause of this many words (0: first sentence)
    // the first sentence of a reply is spoken from its first this many words on and extended as
    // the rest arrives, each frame made shortly before it plays (0: from its end; decision 0014).
    // The last of them may be a word still being written (decision 0036)
    int incremental_words = 4;
    // and this many bytes of them (about 1.7 s of speech; of an open word at most 6 count, its space included)
    int incremental_bytes = 24;
    // sooner (from 12 bytes on) once the speech the words in hand give lasts as long as the LLM
    // takes for this many more tokens at its rate in this turn (0: always incremental_bytes;
    // decision 0030)
    int start_lead_tokens = 4;
    int preroll_ms = 300;               // audio before the press that goes into the utterance
    // "push_to_talk": press and release mark a turn. "vad" (hands-free): speech starts a turn (with
    // the pre-roll) and vad_end_ms of silence ends it; while the reply runs and vad_tail_ms after it
    // the microphone is not listened to (half duplex: the speaker would be heard); a press still
    // interrupts and starts a turn, which the silence ends (decision 0031)
    std::string mode = "push_to_talk";
    // the pipeline's threads run at this nice value (another program on the Pi gets the cores
    // only when the pipeline leaves them; 0: as started). Needs a nice limit (RLIMIT_NICE, e.g.
    // LimitNICE= in a systemd unit or /etc/security/limits.d); without one the daemon says so on
    // stderr and goes on at its nice value (decision 0033)
    int nice = -10;
    // the speech's threads (the TTS thread and its workers) at this real-time priority
    // (SCHED_RR; 0: as the others): another program never delays a frame, whatever its nice
    // value or cgroup. Needs RLIMIT_RTPRIO (LimitRTPRIO= in a systemd unit); without it the daemon
    // says so on stderr (decision 0033)
    int tts_rt_priority = 10;
    int vad_end_ms = 600;
    // hands-free: a turn also ends when its transcript has stayed the same this long, although
    // the energy VAD still hears sound (a fan, a street); 0: vad_end_ms (decision 0044)
    int vad_unchanged_ms = 0;
    int vad_start_ms = 100;             // speech that starts a turn
    int vad_tail_ms = 300;
    // hands-free: a turn that speech started is answered only if its transcript has this word (or
    // words in a row); alternatives, e.g. the spellings the transcriber gives a name, are separated
    // by commas. Empty: every turn is answered. A turn begun by a press needs no word (decision 0034)
    std::string wake_word;
    // core plan (4 cores): STT on all four while it runs; during a reply the LLM on cores
    // 0-2 and TTS on core 3
    int stt_threads = 4;
    int llm_threads_batch = 4, llm_threads_decode = 3, llm_gemv_threads = 2, llm_threads_verify = 3, llm_threads_draft = 3;
    int tts_threads = 1, tts_first_cpu = 3;
    // the first chunk of a reply is rendered on all four cores while the LLM waits (its next
    // tokens are not needed until the first chunk has played); then TTS runs on core 3 alone
    bool tts_boost = true;
    // the reply's audio starts 30 ms before its speech: the silence the speech model makes before
    // the first words (100 to 170 ms) is not played, at most 400 ms of it (decision 0015)
    bool trim_leading_silence = true;
    bool mlock = false;
    // a reply speculated on another text is verified as drafts for the final's reply (llm
    // decisions 0011, 0019)
    bool spec_stale_drafts = true;
    // at each handoff between the engines (speculation to a partial, a partial to the LLM, the
    // LLM to the TTS boost and back) the engine done parks its idle workers at once instead of
    // letting them spin 2 ms on the cores the next one uses (decision 0026)
    bool park_pools = true;
};

// Refuses a value out of range, naming its key (the Pipeline does this before it loads anything).
void check_config(const Config &cfg);

struct TurnStats {
    int turn = 0;
    double audio_s = 0;                 // utterance length
    std::string transcript, reply, heard;
    // ms from the release
    double stt_ms = -1, first_text_ms = -1, first_sentence_ms = -1, tts_first_ms = -1, audible_ms = -1, done_ms = -1;
    double final_start_ms = -1;         // the final transcript began (the LLM step in flight at the release done)
    double stt_final_ms = -1;           // the final transcript's own compute time
    int partials = 0;
    std::string last_partial;           // the last partial transcript (the text the speculation answered)
    double partial_ms_total = 0;
    int spec_tokens = 0;                // reply tokens that were ready at release (speculation hit)
    int stale_drafted = 0, stale_accepted = 0;   // a speculation on another text verified as drafts
    bool interrupted = false;
    int underruns = 0;                  // the playback ran dry while the reply went on
    int n_tool_calls = 0;
    int incremental_words = 0;          // the first sentence's speech began on this many of its words (0: when complete)
    int incremental_bytes = 0;          // and this many bytes
    bool incremental_fragment = false;  // the last of them is a word that was still being written
    double token_ms = 0;                // the LLM's time a token when the speech began (start_lead_tokens)
    double silence_trimmed_ms = 0;      // the leading silence not played
    double speech_end_ms = -1;          // hands-free: the release came this long after the speech ended (-1: a release)
    double tts_frame_ms = -1;           // a frame's mean time after the boost (80 ms of audio)
    std::string stop;
};

// The calling thread's nice value, and its session's (autogroup: without it nice counts only within
// the session); the threads it starts from then on inherit it. If it cannot be set, a note on
// stderr says why (once per process).
void set_nice(int nice);
// The calling thread at SCHED_RR priority prio (0: SCHED_OTHER); false (and a note once) if not allowed.
bool set_realtime(int prio);

class Pipeline {
public:
    Pipeline(const Config &cfg, Sink &sink);   // loads the engines
    ~Pipeline();
    void start();                       // starts the threads (set the callbacks first)
    // input (any thread)
    void press();
    void release();                     // ignored in the hands-free mode (the silence ends the turn)
    void set_mode(const std::string &mode);   // "push_to_talk" or "vad", at once (throws on another)
    bool hands_free() const { return vad_mode_.load(); }
    void set_wake_word(const std::string &list);   // as Config::wake_word, at once (throws if it has no word)
    void audio(const float *pcm16k, int n);   // capture: kept as pre-roll while not pressed
    void capture_failed();              // no more audio comes: an open hands-free turn ends, later ones at a release
    void inject(const std::string &system_text);
    // a new conversation (system prompt and tools; the LLM's tool policy stays)
    void begin(const std::string &system_prompt, const std::vector<g4::ToolSpec> &tools);
    // another voice (a .safetensors from the voice catalog), in `language` ("" keeps the current
    // one): the TTS thread switches before its next sentence (another language loads its model,
    // then frees the old one); on_voice reports it, on_error a failure. Throws at once for a language without a model in tts_models.
    void set_voice(const std::string &voice_safetensors, const std::string &language = "");
    // a press while a tool call waits for its result ends the wait (the call is "not run")
    const std::atomic<bool> &interrupted() const { return reply_cancel_; }
    void shutdown();
    // events (called on the pipeline's threads)
    std::function<void(const std::string &)> on_partial, on_final, on_sentence;
    std::function<void(const TurnStats &)> on_turn;
    std::function<void(const std::string &)> on_error;
    std::function<void(const std::string &, const std::string &)> on_voice;   // the voice now in use (its path, its language)
    std::function<void(bool)> on_vad;   // hands-free: the VAD began (true) or ended (false) a turn (the capture's or the pipeline's thread)
    double load_ms = 0;

private:
    enum class Ev { Press, Release, Inject, Begin };
    struct Event {
        explicit Event(Ev k, std::string t = "", std::vector<g4::ToolSpec> tl = {}) : kind(k), text(std::move(t)), tools(std::move(tl)) {}
        Ev kind;
        std::string text;
        std::vector<g4::ToolSpec> tools;
        // seq: the press a Press or Release belongs to; a Release also carries its time and the
        // audio of its press not taken yet (what comes after it belongs to the next press)
        uint64_t seq = 0;
        Clock::time_point t{};
        std::vector<float> audio;
        bool lost = false;              // audio of this press was dropped past the backlog's limit
        double speech_end_ms = -1;      // hands-free: the silence after the speech at the release
    };
    struct Span { std::string text; int64_t start = 0, end = -1, cur = 0; };
    // grow: the first sentence so far, incomplete (the next item that is not grow completes it)
    // tail: the bytes at the end of a growing text that are a word still being written (with the
    // space before it): the model sees them, but the speech and the heard text stop before them
    struct TtsItem { int turn; std::string text; bool end; bool grow = false; size_t tail = 0; };
    void orch_loop();
    void tts_loop();
    void listen_step();
    void do_reply(const std::vector<float> &tail, bool lost, Clock::time_point released);
    void speculate(const std::string &partial, int64_t stop_at);
    void speculate_inner(const std::string &partial, int64_t stop_at);
    void end_failed_reply();
    void playback_stats(TurnStats &ts);
    std::function<void()> before_tool_;   // in a reply: says its text so far, before a tool runs (pipeline thread)
    void drain_audio();
    void push_audio(const std::vector<float> &a, bool lost);
    bool speakable(const std::string &text) const;
    // the TTS engine of a language (its model folder, the pool as configured, its normalizer)
    std::unique_ptr<p40::Synth> make_tts(const std::string &language) const;
    void tts_push(int turn, const std::string &text, bool end, bool grow = false, size_t tail = 0);
    void tts_one_core();   // the boost's end: TTS on one thread, its other workers parked
    void frame_time(double ms);         // a frame's time after the boost, for TurnStats (TTS thread)
    double frame_sum_ = 0;              // this turn's frames after the boost (under tm_)
    int frame_n_ = 0;
    void speak_growing(const TtsItem &first);
    // ends_first: the turn's first block ends the wait of the LLM (and the boost)
    bool put_audio(int turn, size_t span, const float *pcm, int n, bool ends_first = true);
    void flush_gate(int turn, size_t span);
    std::string heard_text();
    double since_release() const;

    Config cfg_;
    Sink &sink_;
    std::unique_ptr<stt::Recognizer> stt_;
    std::unique_ptr<g4::Session> llm_;
    std::unique_ptr<p40::Synth> tts_;
    p40::Noise noise_;

    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<Event> events_;
    // the longest utterance the transcriber takes, pre-roll included: 60 s are 6001 log-mel
    // frames, 751 encoder frames, the most its position table covers (stt decision 0003)
    static constexpr int64_t kMaxUtterance = 60 * 16000;
    static constexpr size_t kMaxQueued = (size_t)kMaxUtterance;   // samples waiting for the transcriber
    std::vector<float> audio_q_, preroll_;   // audio_q_: the audio of the press press_seq_
    bool queue_lost_ = false;           // audio_q_ was full and audio of this press was dropped
    bool pressed_ = false;
    uint64_t press_seq_ = 0;            // presses so far (under m_)
    // read by the TTS thread without m_ (it holds tm_, and m_ is never taken after tm_)
    std::atomic<bool> stop_{false};
    double token_ms_ = 110;             // the LLM's time a token as last measured (start_lead_tokens)
    Clock::time_point rel_{};         // the release of the turn being answered (pipeline thread)
    std::atomic<bool> reply_cancel_{false}, tts_cancel_{false}, spec_stop_{false};
    std::unique_ptr<stt::Stream> stream_;   // owned by the pipeline thread; cancel() from release()
    uint64_t stream_seq_ = 0;           // the press stream_ belongs to (under m_)
    bool listening_ = false;
    bool turn_open_ = false;            // a press whose release has not come (listening_ too, unless its stream failed)
    uint64_t turn_seq_ = 0;             // the press of the turn being listened to
    bool partials_off_ = false;         // a partial failed: none more this utterance
    int64_t pushed_ = 0, partial_at_ = 0;
    int64_t partial_due_ = 0;           // pushed_ from which the next partial may start
    bool capped_ = false;               // the utterance reached kMaxUtterance (reported once)
    stt::EnergyVad vad_;
    TurnStats cur_;
    std::vector<std::string> injects_;   // inject() while a turn runs: written after it
    std::unique_ptr<Event> begin_;      // begin() likewise
    int turn_ = 0;
    // per sentence of the reply (in the order of spans_): the terminators and closing quotes the
    // splitter dropped after it, which are in the LLM's reply but not in the TTS text (pipeline thread)
    std::vector<std::string> late_;

    // TTS thread
    std::mutex tm_;
    std::condition_variable tcv_;
    std::deque<TtsItem> tq_;
    std::string voice_request_;         // voice to switch to (any thread -> TTS thread)
    std::string lang_request_;          // its language ("" for the current one)
    std::atomic<int> tts_turn_{0}, tts_done_turn_{-1};
    std::vector<Span> spans_;           // under tm_
    Clock::time_point t_tts_first_{};
    bool first_done_ = false;           // the turn's first chunk reached the sink (under tm_)
    // the reply's first samples, held until its speech begins (trim_leading_silence; TTS thread)
    std::vector<float> gate_;
    int gate_turn_ = -1;                // the turn gate_ holds samples of
    int gated_turn_ = -1;               // the turn whose leading silence is dealt with
    double trimmed_ms_ = 0;             // under tm_
    int drop_growing_ = -1;             // the turn whose growing first sentence failed: its later versions are dropped (TTS thread)

    // the hands-free mode (decision 0031): the capture's audio in 20 ms frames (under hf_m_,
    // taken before m_)
    void hands_free_audio(const float *x, int n, std::vector<bool> &began_ended);
    void press_locked(bool vad = false);   // press() with hf_m_ held (vad: speech began the turn)
    // the current turn may be answered on this text (with m_ held): a button began it
    // or joined it, no wake word is set, or the text has it
    bool addressed_locked(const std::string &text) const;
    std::vector<std::string> wake_words_;   // folded (under m_)
    uint64_t addressed_seq_ = 0;        // the last press of a button (under m_)
    void audio_part(const float *x, int n);
    void audio_locked(const float *x, int n);   // audio() with m_ held
    void release_locked();
    std::atomic<bool> vad_mode_{false};
    std::atomic<int> replying_{0};      // releases whose turn has not ended yet
    std::atomic<int64_t> quiet_until_{0};   // steady-clock ns: the microphone is listened to again
    std::mutex hf_m_;
    // hands_free_frame: a 20 ms frame's energy against a tracked noise floor (true: speech)
    bool hands_free_frame(const float *x, int n);
    double hf_ring_[75] = {};           // the last 1.5 s of frame energies (dB)
    int64_t hf_frames_ = 0, hf_quiet_ = 0;   // frames seen; frames since the last speech frame
    std::vector<float> hf_frame_;
    bool hf_turn_ = false, hf_speech_ = false;   // a turn is open; speech was heard in it
    int hf_run_ = 0;                    // speech frames before a turn (decays in silence)
    int64_t hf_turn_frames_ = 0;
    double hf_speech_end_ms_ = -1;      // the last release's silence after the speech
    // a hands-free turn also ends when its transcript has not changed for vad_unchanged_ms of audio:
    // a room's noise passes the energy VAD but gives no words (pipeline thread)
    void hands_free_end(double speech_end_ms);
    bool mic_lost_ = false;             // capture_failed()
    // the pipeline thread's
    std::string hf_text_;
    int64_t hf_text_at_ = 0;            // pushed_ of the partial that first gave hf_text_
    int hf_text_n_ = 0;                 // partials of this turn so far

    std::thread orch_, tts_thread_;
};

}  // namespace vp
