#include "pipeline_internal.h"

#include "p40/normalize.h"
#include "sentences.h"
#include "wake.h"

namespace vp {


void set_nice(int nice) {
    // with autogroups (CONFIG_SCHED_AUTOGROUP, on by default), each session's threads share the
    // CPU as one: a nice value counts only within it, so the session's own is set too
    if (FILE *f = fopen("/proc/self/autogroup", "w")) {
        fprintf(f, "%d", nice);
        fclose(f);   // fails (EPERM) without a nice limit, as setpriority below
    }
    // Linux: PRIO_PROCESS 0 is the calling thread, and a thread starts with its creator's value
    errno = 0;
    const int was = getpriority(PRIO_PROCESS, 0);
    if (errno == 0 && was == nice) return;
    if (setpriority(PRIO_PROCESS, 0, nice) == 0) return;
    static std::atomic<bool> noted{false};
    if (!noted.exchange(true))
        fprintf(stderr, "pi5peak: note: nice %d not set (%s; it needs a nice limit, e.g. LimitNICE=%d in a systemd unit): another program on the Pi competes for the cores on equal terms\n",
                nice, strerror(errno), nice);
}

bool set_realtime(int prio) {
    sched_param sp{};
    sp.sched_priority = prio;
    const int e = pthread_setschedparam(pthread_self(), prio > 0 ? SCHED_RR : SCHED_OTHER, &sp);
    if (e == 0) return true;
    static std::atomic<bool> noted{false};
    if (prio > 0 && !noted.exchange(true))
        fprintf(stderr, "pi5peak: note: real-time priority %d for the speech not set (%s; it needs LimitRTPRIO=%d in a systemd unit or an rtprio limit): another program on the Pi can delay its frames\n",
                prio, strerror(e), prio);
    return false;
}

void check_config(const Config &c) {
    auto range = [](const char *key, int v, int lo, int hi) {
        if (v < lo || v > hi)
            throw std::runtime_error(std::string("config: ") + key + " must be " + std::to_string(lo) + ".." + std::to_string(hi) + ", not " + std::to_string(v));
    };
    const int big = 1 << 30;
    // the reply's room is reserved in the context next to the system prompt, the question and the
    // history: with more than ctx - 1024 every turn would fail as "context full"
    range("max_reply_tokens", c.max_reply_tokens, 1, g4::SessionConfig().ctx - 1024);
    range("partial_ms", c.partial_ms, 0, big);
    range("partial_gap_ms", c.partial_gap_ms, 0, big);
    range("spec_tokens", c.spec_tokens, 0, big);
    range("first_clause_words", c.first_clause_words, 0, big);
    range("incremental_words", c.incremental_words, 0, big);
    range("incremental_bytes", c.incremental_bytes, 0, big);
    range("start_lead_tokens", c.start_lead_tokens, 0, 100);
    // the transcriber takes at most 60 s, and the pre-roll goes into each utterance
    range("preroll_ms", c.preroll_ms, 0, 60000);
    range("max_calls", c.tool_options.max_calls, 0, big);
    range("stt_threads", c.stt_threads, 1, 15);
    range("llm_threads_batch", c.llm_threads_batch, 1, 15);
    range("llm_threads_decode", c.llm_threads_decode, 1, 15);
    range("llm_gemv_threads", c.llm_gemv_threads, 1, 15);
    range("llm_threads_verify", c.llm_threads_verify, 1, 15);
    range("llm_threads_draft", c.llm_threads_draft, 1, 15);
    range("tts_threads", c.tts_threads, 1, 15);
    range("tts_first_cpu", c.tts_first_cpu, 0, 63);
    if (c.mode != "push_to_talk" && c.mode != "vad")
        throw std::runtime_error("config: mode must be \"push_to_talk\" or \"vad\", not \"" + c.mode + "\"");
    range("vad_end_ms", c.vad_end_ms, 100, 10000);
    if (c.vad_unchanged_ms != 0) range("vad_unchanged_ms", c.vad_unchanged_ms, 100, 60000);
    range("vad_start_ms", c.vad_start_ms, 20, 2000);
    range("vad_tail_ms", c.vad_tail_ms, 0, 10000);
    parse_wake_words(c.wake_word);   // throws if it names no word
    range("nice", c.nice, -20, 19);
    range("tts_rt_priority", c.tts_rt_priority, 0, 99);
    if (c.tts_normalize != "auto" && c.tts_normalize != "none")
        throw std::runtime_error("config: tts_normalize must be \"auto\" or \"none\", not \"" + c.tts_normalize + "\"");
    p40::Lang l;
    if (!p40::parse_lang(c.language, l))
        throw std::runtime_error("config: language must be de, en, fr, es or pt, not \"" + c.language + "\"");
}

// The model folder of a language, checked before anything loads from it.
std::string model_dir(const Config &c, const std::string &language) {
    p40::Lang l;
    if (!p40::parse_lang(language, l))
        throw std::runtime_error("language must be de, en, fr, es or pt, not \"" + language + "\"");
    const std::string dir = c.tts_models + "/" + language;
    for (const char *f : {"/tokenizer.json", "/model.safetensors"})
        if (access((dir + f).c_str(), R_OK) != 0)
            throw std::runtime_error("no TTS model for " + language + " in " + dir + ": run engines/tts/scripts/fetch-models.sh " + language);
    return dir;
}


Pipeline::Pipeline(const Config &cfg, Sink &sink) : cfg_(cfg), sink_(sink), noise_(0.3f) {
    check_config(cfg_);   // before anything loads
    vad_mode_ = cfg_.mode == "vad";
    set_wake_word(cfg_.wake_word);
    // before the engines start their threads, which inherit it
    if (cfg_.nice != 0) set_nice(cfg_.nice);
    const auto t0 = Clock::now();
    stt::RecognizerConfig rc;
    rc.threads = cfg_.stt_threads;
    rc.first_cpu = 0;
    stt_ = std::make_unique<stt::Recognizer>(cfg_.stt_model, rc);
    g4::SessionConfig sc;
    sc.model_path = cfg_.llm_model;
    sc.max_reply_tokens = cfg_.max_reply_tokens;
    sc.threads_batch = cfg_.llm_threads_batch;
    sc.threads_decode = cfg_.llm_threads_decode;
    sc.gemv_threads = cfg_.llm_gemv_threads;
    sc.threads_verify = cfg_.llm_threads_verify;
    sc.threads_draft = cfg_.llm_threads_draft;
    sc.mlock = cfg_.mlock;
    sc.stale_drafts = cfg_.spec_stale_drafts;
    llm_ = std::make_unique<g4::Session>(sc);
    tts_ = make_tts(cfg_.language);
    // with the boost, tts_first_cpu is only where tts_loop pins the TTS thread itself: core 3 (the
    // engine's workers stay unpinned, see make_tts)
    if (cfg_.tts_boost) cfg_.tts_first_cpu = 3;
    tts_->set_voice(cfg_.voice);
    llm_->wait_warm();
    llm_->begin(cfg_.system_prompt, cfg_.tools);
    if (cfg_.tool_options.runner)
        cfg_.tool_options.runner = [this, run = cfg_.tool_options.runner](const g4::ToolCall &c) {
            if (before_tool_) before_tool_();
            return run(c);
        };
    llm_->set_tool_options(cfg_.tool_options);
    load_ms = ms_since(t0);
}

void Pipeline::start() {
    if (orch_.joinable()) return;
    orch_ = std::thread([this] { orch_loop(); });
    tts_thread_ = std::thread([this] { tts_loop(); });
}

Pipeline::~Pipeline() { shutdown(); }

void Pipeline::shutdown() {
    {
        std::lock_guard<std::mutex> l(m_);
        if (stop_) return;
        stop_ = true;
        reply_cancel_ = true; tts_cancel_ = true; spec_stop_ = true;
        if (stream_) stream_->end();
    }
    cv_.notify_all();
    { std::lock_guard<std::mutex> l(tm_); }
    tcv_.notify_all();
    if (orch_.joinable()) orch_.join();
    if (tts_thread_.joinable()) tts_thread_.join();
}

// ---------------------------------------------------------------- input

void Pipeline::press() {
    std::lock_guard<std::mutex> h(hf_m_);
    press_locked();
}

void Pipeline::press_locked(bool vad) {
    {
        std::lock_guard<std::mutex> l(m_);
        if (stop_) return;
        if (pressed_) {   // the open turn goes on, with the speech heard in it so far
            if (!vad) addressed_seq_ = press_seq_;   // a button during a turn speech began: no wake word needed
            return;
        }
        pressed_ = true;
        if (vad_mode_) { hf_turn_ = true; hf_speech_ = false; hf_turn_frames_ = 0; hf_run_ = 0; }
        // stop everything at once; the pipeline thread cleans up when it sees the event
        reply_cancel_ = true; tts_cancel_ = true; spec_stop_ = true;
        sink_.drop();
        audio_q_ = std::move(preroll_);   // the pre-roll starts the utterance
        preroll_.clear();
        queue_lost_ = false;
        Event e(Ev::Press);
        e.seq = ++press_seq_;
        if (!vad) addressed_seq_ = press_seq_;
        events_.push_back(std::move(e));
    }
    cv_.notify_all();
    // tm_ taken once: a wait on tcv_ (the first chunk's, in do_reply) that has just seen
    // tts_cancel_ false is blocked by now and gets the notification, instead of sleeping 400 ms
    { std::lock_guard<std::mutex> l(tm_); }
    tcv_.notify_all();
}

void Pipeline::release() {
    std::lock_guard<std::mutex> h(hf_m_);
    if (vad_mode_ && !mic_lost_) return;   // the silence ends a hands-free turn (if there is a microphone to hear it)
    hf_turn_ = false;
    hf_speech_end_ms_ = -1;
    release_locked();
}

void Pipeline::capture_failed() {
    {
        std::lock_guard<std::mutex> h(hf_m_);
        mic_lost_ = true;
        if (!vad_mode_ || !hf_turn_) return;
        hf_turn_ = false;   // no silence would end it
        hf_run_ = 0;
        hf_speech_end_ms_ = -1;
        release_locked();
    }
    if (on_vad) on_vad(false);
}

void Pipeline::release_locked() {
    {
        std::lock_guard<std::mutex> l(m_);
        if (!pressed_) return;
        pressed_ = false;
        Event e(Ev::Release);
        e.seq = press_seq_;
        e.t = Clock::now();
        e.speech_end_ms = hf_speech_end_ms_;
        replying_++;   // the microphone is not listened to (hands-free) until this turn ends
        spec_stop_ = true;
        // the audio not yet taken belongs to this utterance and goes with its event (a quick
        // new press must not mix in)
        e.audio = std::move(audio_q_);
        audio_q_.clear();
        e.lost = queue_lost_;
        queue_lost_ = false;
        // a running partial ends and the final follows. The stream of an earlier press (its final
        // still being computed while this press waits in the queue) is not this release's to cancel.
        if (stream_ && stream_seq_ == press_seq_) stream_->cancel();
        events_.push_back(std::move(e));
    }
    cv_.notify_all();
}

void Pipeline::audio(const float *x, int n) {
    // Hands-free, a turn begins and ends inside a block, and the pre-roll holds only 300 ms: a large
    // block goes in parts, or the beginning of the speech in it would leave the pre-roll before the
    // VAD has seen it. Parts of 80 ms, the web UI's blocks: smaller ones are taken as they come.
    constexpr int kPart = 1280;
    for (; vad_mode_ && n > kPart; x += kPart, n -= kPart) audio_part(x, kPart);
    audio_part(x, n);
}

void Pipeline::audio_part(const float *x, int n) {
    {
        std::lock_guard<std::mutex> l(m_);
        audio_locked(x, n);
    }
    if (!vad_mode_) return;
    std::vector<bool> ev;
    hands_free_audio(x, n, ev);
    if (on_vad) for (bool b : ev) on_vad(b);   // with no lock held
}

void Pipeline::set_mode(const std::string &mode) {
    if (mode != "push_to_talk" && mode != "vad") throw std::runtime_error("mode must be \"push_to_talk\" or \"vad\", not \"" + mode + "\"");
    const bool vad = mode == "vad";
    bool ended = false;   // the open hands-free turn ends now
    {
        std::lock_guard<std::mutex> h(hf_m_);
        if (vad == vad_mode_) return;
        bool held;
        { std::lock_guard<std::mutex> l(m_); held = pressed_; }
        ended = !vad && hf_turn_ && held;
        if (ended) { hf_speech_end_ms_ = -1; release_locked(); }
        vad_mode_ = vad;
        // a turn held by the button goes on hands-free: the silence ends it
        hf_turn_ = vad && held;
        hf_speech_ = hf_turn_;
        hf_run_ = 0;
        hf_turn_frames_ = 0;
        hf_quiet_ = 0;   // not the silence before the last switch, which would end this turn at once
        hf_frame_.clear();
    }
    if (ended && on_vad) on_vad(false);
}

void Pipeline::set_wake_word(const std::string &list) {
    std::vector<std::string> w = parse_wake_words(list);
    std::lock_guard<std::mutex> l(m_);
    wake_words_ = std::move(w);
}

bool Pipeline::addressed_locked(const std::string &text) const {
    return wake_words_.empty() || turn_seq_ == addressed_seq_ || has_wake_word(text, wake_words_);
}

// A frame is speech 10 dB above the noise floor (and above -60 dBFS), as in stt::EnergyVad. The floor is the quietest
// frame of the last 1.5 s: speech always has a dip between its words within that, a steady noise
// (a fan, a street, a microphone whose gain the browser raised) becomes the floor 1.5 s after it
// begins, however loud. stt::EnergyVad's absolute -35 dBFS (for push-to-talk's first frames) and
// its slowly rising floor take such a noise for speech for minutes. A noise that begins suddenly
// can start one turn, which ends without words (hands_free_end, or once it is the floor).
bool Pipeline::hands_free_frame(const float *x, int n) {
    constexpr int kRing = (int)(sizeof hf_ring_ / sizeof hf_ring_[0]);
    double acc = 0;
    for (int i = 0; i < n; i++) acc += (double)x[i] * x[i];
    const double e = 10.0 * std::log10(acc / n + 1e-12);
    if (hf_frames_ == 0) for (double &r : hf_ring_) r = e;
    hf_ring_[hf_frames_++ % kRing] = e;
    double floor = e;
    for (double r : hf_ring_) floor = std::min(floor, r);
    const bool speech = e > -60.0 && e > floor + 10.0;
    hf_quiet_ = speech ? 0 : hf_quiet_ + 1;
    return speech;
}

// Hands-free (decision 0031): 20 ms frames through an energy VAD of its own. Out of a turn, speech
// for vad_start_ms (counted up in speech frames, down in silent ones) presses, and the pre-roll
// holds its onset; in a turn, vad_end_ms of silence after speech releases (8 s without speech: a
// press that was not followed by speech). While a reply runs and vad_tail_ms after it, the frames
// are not looked at, so the reply's own sound from the speaker does not start a turn.
void Pipeline::hands_free_audio(const float *x, int n, std::vector<bool> &ev) {
    constexpr int kFrame = 320;
    constexpr int64_t kNoSpeechFrames = 8000 / 20;
    std::lock_guard<std::mutex> h(hf_m_);
    if (!vad_mode_) return;
    for (int i = 0; i < n;) {
        const int take = std::min(n - i, kFrame - (int)hf_frame_.size());
        hf_frame_.insert(hf_frame_.end(), x + i, x + i + take);
        i += take;
        if ((int)hf_frame_.size() < kFrame) break;
        const int64_t now = Clock::now().time_since_epoch().count();
        const bool busy = !hf_turn_ && (replying_.load() > 0 || now < quiet_until_.load());
        if (busy) { hf_run_ = 0; hf_frame_.clear(); continue; }
        const bool speech = hands_free_frame(hf_frame_.data(), kFrame);
        hf_frame_.clear();
        if (!hf_turn_) {
            hf_run_ = speech ? hf_run_ + 1 : std::max(0, hf_run_ - 1);
            if (hf_run_ * 20 >= cfg_.vad_start_ms) { press_locked(true); hf_speech_ = true; ev.push_back(true); }
            continue;
        }
        hf_turn_frames_++;
        // after a press, speech is what would also begin a turn: the sound of the tap is not
        if (!hf_speech_) {
            hf_run_ = speech ? hf_run_ + 1 : std::max(0, hf_run_ - 1);
            hf_speech_ = hf_run_ * 20 >= cfg_.vad_start_ms;
        }
        const double silent_ms = hf_quiet_ * 20.0;
        if ((hf_speech_ && silent_ms >= cfg_.vad_end_ms) || (!hf_speech_ && hf_turn_frames_ >= kNoSpeechFrames)) {
            hf_speech_end_ms_ = hf_speech_ ? silent_ms : -1;
            hf_turn_ = false;
            hf_run_ = 0;
            release_locked();
            ev.push_back(false);
        }
    }
}

// The open hands-free turn ends as after a pause, although the energy VAD still hears sound: its
// transcript has stayed the same over vad_unchanged_ms of audio (vad_end_ms if 0) (a fan, a street, a microphone's gain
// raised by the browser), or it has reached the transcriber's 60 s (a radio). Pipeline thread.
void Pipeline::hands_free_end(double speech_end_ms) {
    {
        std::lock_guard<std::mutex> h(hf_m_);
        if (!vad_mode_ || !hf_turn_) return;
        {
            std::lock_guard<std::mutex> l(m_);
            if (press_seq_ != turn_seq_) return;   // a later press: not this turn's to end
        }
        hf_speech_end_ms_ = speech_end_ms;
        hf_turn_ = false;
        hf_run_ = 0;
        release_locked();
    }
    if (on_vad) on_vad(false);
}

void Pipeline::audio_locked(const float *x, int n) {
    if (pressed_) {
        // at most 60 s waiting for the transcriber: a client that sends faster than the pipeline
        // takes it cannot grow the backlog without bound. What is past it is dropped, and it lies
        // past the utterance's own 60 s (push_audio), which reports it.
        const size_t room = audio_q_.size() < kMaxQueued ? kMaxQueued - audio_q_.size() : 0;
        const size_t take = std::min<size_t>((size_t)std::max(n, 0), room);
        if (take < (size_t)std::max(n, 0)) queue_lost_ = true;
        audio_q_.insert(audio_q_.end(), x, x + take);
        cv_.notify_all();
    } else {
        preroll_.insert(preroll_.end(), x, x + n);
        const size_t keep = (size_t)cfg_.preroll_ms * 16;
        if (preroll_.size() > keep) preroll_.erase(preroll_.begin(), preroll_.end() - keep);
    }
}

void Pipeline::inject(const std::string &text) {
    { std::lock_guard<std::mutex> l(m_); events_.emplace_back(Ev::Inject, text); }
    cv_.notify_all();
}

void Pipeline::begin(const std::string &system_prompt, const std::vector<g4::ToolSpec> &tools) {
    { std::lock_guard<std::mutex> l(m_); events_.emplace_back(Ev::Begin, system_prompt, tools); }
    cv_.notify_all();
}

double Pipeline::since_release() const { return ms_since(rel_); }

}  // namespace vp
