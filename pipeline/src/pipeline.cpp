#include "pipeline.h"

#include <pthread.h>
#include <sys/resource.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "../../tts/src/normalize.h"
#include "sentences.h"
#include "wake.h"

namespace vp {

namespace {
// The reply's first frames are made on all cores while the LLM waits (decision 0002) until
// kBoostLead of audio is queued, at most kBoostFrames frames: a lead for the frames that follow on
// one core (65 ms each while the LLM decodes) and a growing sentence's extensions; counted in
// audio, because the silence before the first words is not played (decision 0015)
constexpr int64_t kBoostLead = Sink::kRate / 4;
constexpr int kBoostFrames = 8;
// the incremental speech's position in its text (speak_growing): kBytesPerFrame bytes of the
// normalized text a frame (fast speech: 1.15 to 1.67 were measured); extended when it comes
// within kMarginBytes of the text's end, waits for text within kLastBytes of it
constexpr double kBytesPerFrame = 1.7;
constexpr int kMarginBytes = 20, kLastBytes = 6;
// start_lead_tokens (decision 0030): the speech a start on b bytes gives before it waits for text,
// from the start on: (b - kLastBytes) / kBytesPerFrame frames of 80 ms, less the leading silence
// (about 150 ms, not played), and about 75 ms from the start to the first audio; the boost slows
// the LLM by about kBoostSlowMs; pieces closer than kBurstMs come from the speculation at once
constexpr double kLeadSilenceMs = 150, kStartToAudioMs = 75, kBoostSlowMs = 110, kBurstMs = 30;
constexpr size_t kMinStartBytes = 12;
double start_speech_ms(size_t bytes) {
    return bytes <= (size_t)kLastBytes ? 0 : (double)(bytes - kLastBytes) / kBytesPerFrame * 80.0 - kLeadSilenceMs + kStartToAudioMs;
}
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
void pin_self(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}
std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// The text up to its last complete word: a word is complete when a space or a line break follows it.
std::string complete_words(const std::string &p) {
    const size_t cut = p.find_last_of(" \n");
    return cut == std::string::npos ? "" : trim(p.substr(0, cut));
}

// The word still being written: what follows the last space or line break, if it is letters only
// (ASCII, and the two-byte Latin letters) and whole characters; otherwise empty.
std::string open_word(const std::string &p) {
    const size_t cut = p.find_last_of(" \n");
    if (cut == std::string::npos || cut + 1 == p.size()) return "";
    const std::string w = p.substr(cut + 1);
    for (size_t i = 0; i < w.size(); i++) {
        const unsigned char c = (unsigned char)w[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) continue;
        if (c < 0xC3 || c > 0xC9 || i + 1 == w.size()) return "";
        const unsigned char d = (unsigned char)w[++i];
        if ((d & 0xC0) != 0x80 || (c == 0xC3 && (d == 0x97 || d == 0xB7))) return "";   // U+00D7, U+00F7
    }
    return w;
}

int count_words(const std::string &g) {
    int words = 0;
    for (size_t i = 0; i < g.size(); i++) words += (i == 0 || g[i - 1] == ' ' || g[i - 1] == '\n') && g[i] != ' ' && g[i] != '\n';
    return words;
}
const char *stop_name(g4::StopReason r) {
    switch (r) {
        case g4::StopReason::EndOfTurn: return "end";
        case g4::StopReason::TokenLimit: return "token_limit";
        case g4::StopReason::Interrupted: return "interrupted";
        case g4::StopReason::ContextFull: return "context_full";
        case g4::StopReason::ToolCall: return "tool_call";
    }
    return "?";
}
}  // namespace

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
static std::string model_dir(const Config &c, const std::string &language) {
    p40::Lang l;
    if (!p40::parse_lang(language, l))
        throw std::runtime_error("language must be de, en, fr, es or pt, not \"" + language + "\"");
    const std::string dir = c.tts_models + "/" + language;
    for (const char *f : {"/tokenizer.json", "/model.safetensors"})
        if (access((dir + f).c_str(), R_OK) != 0)
            throw std::runtime_error("no TTS model for " + language + " in " + dir + ": run tts/scripts/fetch-models.sh " + language);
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
// transcript has stayed the same over vad_end_ms of audio (a fan, a street, a microphone's gain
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

// ---------------------------------------------------------------- pipeline thread

void Pipeline::set_voice(const std::string &path, const std::string &language) {
    if (path.empty()) throw std::runtime_error("voice: empty path");
    if (!language.empty()) model_dir(cfg_, language);   // refused now, not after the switch
    std::lock_guard<std::mutex> l(tm_);
    voice_request_ = path;
    lang_request_ = language;
    tcv_.notify_all();
}

std::unique_ptr<p40::Synth> Pipeline::make_tts(const std::string &language) const {
    const std::string dir = model_dir(cfg_, language);
    // threads inherit their creator's CPU mask: made on the TTS thread (pinned to one core), the
    // boost's unpinned workers would all share that core (a 1.4 s first chunk after a language
    // switch instead of 28 ms, decision 0009), so every core is allowed while the engine starts its threads
    cpu_set_t was;
    const bool got = pthread_getaffinity_np(pthread_self(), sizeof was, &was) == 0;
    cpu_set_t all;
    CPU_ZERO(&all);
    const long n_cpu = sysconf(_SC_NPROCESSORS_CONF);
    for (long c = 0; c < n_cpu && c < CPU_SETSIZE; c++) CPU_SET(c, &all);
    pthread_setaffinity_np(pthread_self(), sizeof all, &all);
    struct Restore {
        bool got; cpu_set_t s;
        ~Restore() { if (got) pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
    } restore{got, was};
    // the engine's workers inherit the real-time priority (and drop it again here), so a boost
    // frame does not wait for a worker another program holds back (decision 0033)
    struct Rt {
        int policy = SCHED_OTHER;
        sched_param was{};
        bool on = false;
        explicit Rt(int prio) {
            if (prio <= 0 || pthread_getschedparam(pthread_self(), &policy, &was) != 0) return;
            on = set_realtime(prio);
        }
        ~Rt() { if (on) pthread_setschedparam(pthread_self(), policy, &was); }   // as it was (the TTS thread stays real-time)
    } rt(cfg_.tts_rt_priority);
    // boost: a pool of 4 (the TTS thread itself on core 3; first_cpu -1 leaves its 3 workers
    // unpinned, for the scheduler to place while the LLM waits), 1 thread by default
    std::unique_ptr<p40::Synth> s = cfg_.tts_boost ? std::make_unique<p40::Synth>(dir, 4, true, 0.f, -1)
                                                   : std::make_unique<p40::Synth>(dir, cfg_.tts_threads, true, 0.f, cfg_.tts_first_cpu);
    if (cfg_.tts_boost) s->set_threads(1);
    if (cfg_.tts_normalize == "auto") {   // else "none" (checked by check_config)
        p40::Lang l;
        p40::parse_lang(language, l);
        s->normalize = [l](const std::string &text) { return p40::normalize_text(text, l); };
    }
    return s;
}


void Pipeline::orch_loop() {
    pin_self(0);
    for (;;) {
        Event ev(Ev::Inject);
        bool have = false;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait_for(l, std::chrono::milliseconds(20), [&] { return stop_ || !events_.empty() || (listening_ && !audio_q_.empty()); });
            if (stop_) return;
            if (!events_.empty()) { ev = std::move(events_.front()); events_.pop_front(); have = true; }
        }
        try {
            if (have && ev.kind == Ev::Press) {
                // first, so that the turn has its event at the release also if its stream fails (0041)
                cur_ = TurnStats();
                cur_.turn = ++turn_;
                turn_open_ = true;
                {
                    std::lock_guard<std::mutex> l(m_);
                    stream_ = stt_->stream(stt::StreamConfig{cfg_.partial_ms});
                    stream_seq_ = ev.seq;
                    // a later press (its event queued behind this one) keeps its cancel in force:
                    // this utterance gets its transcript but no reply
                    const bool later = press_seq_ != ev.seq;
                    reply_cancel_ = later || stop_;               // (a shutdown's stays in force, too)
                    spec_stop_ = later || !pressed_ || stop_;     // released already: no speculation
                    if (later || !pressed_) stream_->cancel();    // (no partial either; the final follows)
                    if (stop_) stream_->end();
                }
                listening_ = true;
                turn_seq_ = ev.seq;
                partials_off_ = false;
                capped_ = false;
                pushed_ = partial_at_ = partial_due_ = 0;
                vad_.reset();
                hf_text_n_ = 0;
            } else if (have && ev.kind == Ev::Release) {
                if (listening_) {
                    listening_ = false;
                    cur_.speech_end_ms = ev.speech_end_ms;
                    try {
                        do_reply(ev.audio, ev.lost, ev.t);
                    } catch (const std::exception &e) {   // the turn still ends with its event
                        if (on_error) on_error(e.what());
                        { std::lock_guard<std::mutex> l(m_); stream_.reset(); }
                        end_failed_reply();
                        cur_.stop = "error";
                        if (on_turn) on_turn(cur_);
                    }
                } else if (turn_open_) {   // its stream failed at the press (reported then)
                    cur_.speech_end_ms = ev.speech_end_ms;
                    cur_.stop = "error";
                    if (on_turn) on_turn(cur_);
                }
                turn_open_ = false;
                // hands-free: the microphone is listened to again vad_tail_ms from now (the room's echo)
                // (at once after a turn without the wake word: nothing was played, and the next words may have it)
                if (cur_.stop != "no_wake_word")
                    quiet_until_ = (Clock::now() + std::chrono::milliseconds(cfg_.vad_tail_ms)).time_since_epoch().count();
                replying_--;
            } else if (have && ev.kind == Ev::Inject) {
                injects_.push_back(ev.text);   // written between turns
            } else if (have && ev.kind == Ev::Begin) {
                begin_ = std::make_unique<Event>(ev);   // between turns
                injects_.clear();
            }
            if (listening_) listen_step();
            else {
                if (begin_) {
                    std::unique_ptr<Event> b = std::move(begin_);   // tried once
                    llm_->begin(b->text, b->tools);
                    cfg_.system_prompt = b->text; cfg_.tools = b->tools;
                }
                std::vector<std::string> inj;
                inj.swap(injects_);
                for (auto &t : inj) {
                    try {
                        llm_->inject(t, nullptr);
                    } catch (const std::exception &e) {   // the others are still written
                        if (on_error) on_error(e.what());
                    }
                }
                llm_->idle_work(&reply_cancel_);
            }
        } catch (const std::exception &e) {
            if (on_error) on_error(e.what());   // listening goes on; a release still ends the turn
        }
    }
}

// The reply failed after its speech may have begun: no more text comes, so the TTS thread speaks the
// complete words it has and waits for nothing more (it would until the next press, and a voice
// change with it, decision 0041). As after any reply, what it queued is played before the turn
// ends (hands-free, the microphone would hear it otherwise), and a press ends it at once.
void Pipeline::end_failed_reply() {
    const int turn = cur_.turn;
    if (tts_turn_ != turn) return;   // it failed before its speech
    tts_push(turn, "", true);
    while (!reply_cancel_ && !(tts_done_turn_ == turn && sink_.idle())) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (reply_cancel_) {
        cur_.interrupted = true;
        cur_.heard = heard_text();
    }
    playback_stats(cur_);
}

void Pipeline::drain_audio() {
    std::vector<float> a;
    bool lost = false;
    {
        std::lock_guard<std::mutex> l(m_);
        if (press_seq_ != turn_seq_) return;   // the audio of a later press is not this turn's
        a.swap(audio_q_);
        lost = queue_lost_;
        queue_lost_ = false;
    }
    push_audio(a, lost);
}

// The utterance stops at the transcriber's 60 s, pre-roll included: a button held for longer (or
// stuck) grows neither the memory nor the work, and the release answers the first 60 s. The audio
// dropped past them (here, or by audio() when the backlog was full: lost) is reported once.
void Pipeline::push_audio(const std::vector<float> &a, bool lost) {
    const int64_t n = std::min<int64_t>((int64_t)a.size(), std::max<int64_t>(0, kMaxUtterance - pushed_));
    if ((lost || n < (int64_t)a.size()) && !capped_) {
        capped_ = true;
        if (on_error) on_error("stt: the utterance is longer than the transcriber's 60 s: the audio past 60 s is dropped, and the transcript is of the first 60 s");
        hands_free_end(0);   // no partial follows, so only a pause would end it
    }
    if (n <= 0) return;
    stream_->push(a.data(), (int)n);
    vad_.push(a.data(), (int)n);
    pushed_ += n;
}

void Pipeline::listen_step() {
    drain_audio();
    // a partial that fails for a cause other than a cancel would fail again on every step: it is
    // reported once and partials stop for this utterance
    auto failed = [&](const std::exception &e) {
        partials_off_ = true;
        if (on_error) on_error(std::string("stt partial: ") + e.what() + " (no more partials in this utterance)");
    };
    if (partials_off_) { stream_->step(false); return; }   // the complete log-mel frames still go ahead
    bool changed = false;
    const int before = stream_->stats.partials;
    const double ms_before = stream_->stats.ms_partials;
    try {
        changed = stream_->step(pushed_ >= partial_due_);
    } catch (const stt::Cancelled &) {
        return;   // the release (or shutdown) cut a partial short
    } catch (const std::exception &e) {
        failed(e);
        return;
    }
    if (stream_->stats.partials != before) {
        if (cfg_.park_pools) stt_->park();   // the LLM follows on the same cores
        // the audio that came during the encode is pushed after it: the next partial is due
        // partial_ms after this one began, or partial_gap_ms after its encode ended
        partial_at_ = pushed_;
        const double enc = stream_->stats.ms_partials - ms_before;
        const int64_t gap = cfg_.partial_gap_ms > 0 ? (int64_t)enc + cfg_.partial_gap_ms : 0;
        partial_due_ = partial_at_ + 16 * std::max<int64_t>(cfg_.partial_ms, gap);
        if (vad_mode_) {
            const std::string &t = stream_->partial();
            bool speech;   // before there is any (after a press), the same empty text ends nothing
            { std::lock_guard<std::mutex> h(hf_m_); speech = hf_speech_; }
            if (!speech || hf_text_n_++ == 0 || t != hf_text_) {
                hf_text_ = t;
                hf_text_at_ = partial_at_;
            } else if (partial_at_ - hf_text_at_ >= (int64_t)cfg_.vad_end_ms * 16) {
                hands_free_end((pushed_ - hf_text_at_) / 16.0);
            }
        }
    }
    cur_.partials = stream_->stats.partials;
    cur_.partial_ms_total = stream_->stats.ms_partials;
    if (changed && !stream_->partial().empty()) {
        if (on_partial) on_partial(stream_->partial());
        cur_.last_partial = stream_->partial();
        speculate(stream_->partial(), partial_due_);
    } else if (!cur_.last_partial.empty() && pushed_ < partial_due_ && !spec_stop_) {
        // a partial that gave the same text, or none due yet: the speculation on the text goes on
        // until the next partial is due (it stopped for this one; decision 0032)
        speculate(cur_.last_partial, partial_due_);
    }
}

// LLM prefill of the partial and a speculative reply, until the next partial is due or the
// button is released.
void Pipeline::speculate(const std::string &partial, int64_t stop_at) {
    {
        // a draft is served only for the very text it answers, so one on a text without the wake
        // word never would be: talk that is not meant for the assistant costs no LLM work
        std::lock_guard<std::mutex> l(m_);
        if (!addressed_locked(partial)) return;
    }
    try {
        speculate_inner(partial, stop_at);
    } catch (const std::exception &e) {   // speculation is an optimization: listening goes on
        if (on_error) on_error(std::string("speculation: ") + e.what());
    }
    if (cfg_.park_pools) llm_->park();   // a partial or the final follows on the same cores
}

void Pipeline::speculate_inner(const std::string &partial, int64_t stop_at) {
    if (!cfg_.speculate) return;
    llm_->user_partial(partial, &spec_stop_);
    if (spec_stop_) return;
    if (llm_->speculation_finished() || llm_->speculated_tokens() >= cfg_.spec_tokens) return;
    llm_->speculate(partial, cfg_.spec_tokens, [&] {
        if (spec_stop_) return true;
        // the audio goes to the STT stream and the VAD between the forwards, so the next partial
        // is due on time
        drain_audio();
        return pushed_ >= stop_at;
    });
}

void Pipeline::tts_one_core() {
    tts_->set_threads(1);
    if (cfg_.park_pools) tts_->park();
}

void Pipeline::frame_time(double ms) {
    std::lock_guard<std::mutex> l(tm_);
    frame_sum_ += ms;
    frame_n_++;
}

void Pipeline::tts_push(int turn, const std::string &text, bool end, bool grow, size_t tail) {
    { std::lock_guard<std::mutex> l(tm_); tq_.push_back({turn, text, end, grow, tail}); }
    tcv_.notify_all();
}

void Pipeline::do_reply(const std::vector<float> &tail, bool lost, Clock::time_point released) {
    TurnStats &ts = cur_;
    rel_ = released;
    ts.final_start_ms = since_release();
    // the rest up to the release (audio_q_ now belongs to the next press, if any)
    push_audio(tail, lost);
    ts.audio_s = pushed_ / 16000.0;
    std::string final;
    bool stt_failed = false;
    if (!vad_.any_speech()) {
        // no frame with speech energy (a tap of the button): no transcript (the model would
        // read something into silence, e.g. "Mm.")
        final.clear();
    } else {
        try {
            final = stream_->finish();
            if (cfg_.park_pools) stt_->park();
        } catch (const stt::Cancelled &) {   // the shutdown's
        } catch (const std::exception &e) {
            stt_failed = true;
            if (on_error) on_error(std::string("stt: ") + e.what());
        }
    }
    ts.stt_final_ms = stream_->stats.ms_final;
    { std::lock_guard<std::mutex> l(m_); stream_.reset(); }
    ts.stt_ms = since_release();
    ts.transcript = final;
    if (on_final) on_final(final);
    const int turn = ts.turn;
    {
        // a press that came meanwhile stays in force (checked and reset under the press lock);
        // the lock order is m_ then tm_ (the TTS thread never takes m_)
        std::lock_guard<std::mutex> l(m_);
        if (trim(final).empty() || reply_cancel_) {
            // a failed final is no silence; a press that came meanwhile has interrupted the turn
            ts.stop = !trim(final).empty() || (stt_failed && reply_cancel_) ? "interrupted" : stt_failed ? "error" : "no_speech";
            ts.interrupted = ts.stop == "interrupted";
        } else if (!addressed_locked(final)) {
            ts.stop = "no_wake_word";   // not meant for the assistant: no reply, and not in the conversation
        } else {
            sink_.start_turn();
            {
                std::lock_guard<std::mutex> l2(tm_);
                spans_.clear();
                tq_.clear();
                t_tts_first_ = Clock::time_point{};
                frame_sum_ = 0;
                frame_n_ = 0;
                first_done_ = false;
                trimmed_ms_ = 0;
                tts_turn_ = turn;   // with first_done_: the turn before must not set it from here on
            }
            tts_cancel_ = false;
        }
    }
    late_.clear();
    if (!ts.stop.empty()) {
        if (on_turn) on_turn(ts);
        return;
    }
    SentenceSplitter split;
    split.first_clause_words = cfg_.first_clause_words;
    std::string grown;   // the sentence in progress as far as TTS has it while it is incomplete
    size_t grown_tail = 0;   // its bytes that were a word still being written (TtsItem::tail)
    double last_piece = -1, tok_sum = 0;   // the LLM's rate in this turn (start_lead_tokens)
    int tok_n = 0;
    auto on_text = [&](const std::string &piece) {
        if (ts.first_text_ms < 0) ts.first_text_ms = since_release();
        ts.reply += piece;
        {
            const double now = since_release();
            if (last_piece >= 0 && now - last_piece > kBurstMs && ts.incremental_words == 0) { tok_sum += now - last_piece; tok_n++; }
            last_piece = now;
        }
        for (auto &s : split.add(piece)) {
            const bool first = ts.first_sentence_ms < 0;
            if (first) ts.first_sentence_ms = since_release();
            if (on_sentence) on_sentence(s);
            late_.emplace_back();
            tts_push(turn, s, false);
            const bool was_grown = !grown.empty();
            grown.clear();
            grown_tail = 0;
            if (first && cfg_.tts_boost && !was_grown) {
                // the LLM waits here while TTS renders the first chunk on all cores
                if (cfg_.park_pools) llm_->park();
                std::unique_lock<std::mutex> l(tm_);
                tcv_.wait_for(l, std::chrono::milliseconds(400), [&] { return first_done_ || tts_cancel_.load(); });
            }
        }
        // a "!" or closing quote after a sentence already handed out: not read, but heard as part
        // of it (truncate_last_reply matches the heard text against the reply's tokens)
        const std::string late = split.take_late();
        if (!late.empty() && !late_.empty()) late_.back() += late;
        // the sentence in progress, up to its last complete word: from incremental_words words and
        // incremental_bytes bytes on (about 1.2 s of speech, time for the LLM's next words; 4 short
        // words were 0.6 s, and the speech waited for text) TTS is handed each longer version.
        // It speaks the first sentence from then on, a later one only if the audio queued before
        // it runs short (decision 0014). With start_lead_tokens, from fewer bytes once their
        // speech outlasts that many more of the LLM's tokens (decision 0030).
        if (cfg_.incremental_words > 0) {
            const std::string g = complete_words(split.pending());
            const int words = count_words(g);
            const double tok_ms = tok_n > 0 ? tok_sum / tok_n : token_ms_;
            auto enough_for = [&](size_t bytes) {
                return bytes >= (size_t)cfg_.incremental_bytes ||
                       (cfg_.start_lead_tokens > 0 && bytes >= kMinStartBytes &&
                        start_speech_ms(bytes) >= cfg_.start_lead_tokens * tok_ms + kBoostSlowMs);
            };
            const bool begins = grown.empty() && ts.first_sentence_ms < 0;   // of the first sentence
            // after a start with an open word, the next version is the one with another whole word
            const bool longer = grown_tail > 0 ? g.size() > grown.size() - grown_tail : g != grown;
            bool send = words >= cfg_.incremental_words && (!grown.empty() || enough_for(g.size())) && longer;
            size_t tail = 0;
            std::string out = g;
            int n_words = words;
            size_t n_bytes = g.size();
            if (!send && begins && words > 0) {
                // the first sentence also starts with a word still being written as its last word.
                // The speech stops at the end of the last complete word, and the open word lets it
                // come that near (without it, it stops kLastBytes before): so many bytes count
                const std::string open = open_word(split.pending());
                const size_t reach = std::min(g.size() + 1 + open.size(), g.size() + (size_t)kLastBytes);
                if (!open.empty() && words + 1 >= cfg_.incremental_words && enough_for(reach)) {
                    send = true;
                    tail = open.size() + 1;
                    out = g + " " + open;
                    n_words = words + 1;
                    n_bytes = reach;
                }
            }
            if (send) {
                if (begins) {
                    ts.incremental_words = n_words;
                    ts.incremental_bytes = (int)n_bytes;
                    ts.incremental_fragment = tail > 0;
                    ts.token_ms = tok_ms;
                }
                grown = out;
                grown_tail = tail;
                tts_push(turn, out, false, true, tail);
                if (begins && cfg_.tts_boost) {
                    // the LLM waits while TTS renders the first frames on all cores
                    if (cfg_.park_pools) llm_->park();
                    std::unique_lock<std::mutex> l(tm_);
                    tcv_.wait_for(l, std::chrono::milliseconds(400), [&] { return first_done_ || tts_cancel_.load(); });
                }
            }
        }
    };
    // the text before a tool call is said now, not once the tool has returned; also without a full stop
    auto flush_text = [&] {
        if (reply_cancel_) return;
        const std::string rest = split.flush();
        if (rest.empty()) return;
        if (ts.first_sentence_ms < 0) ts.first_sentence_ms = since_release();
        if (on_sentence) on_sentence(rest);
        late_.emplace_back();
        tts_push(turn, rest, false);
        grown.clear();
        grown_tail = 0;
    };
    struct ToolFlush {   // also taken back when the reply throws: it uses this turn's variables
        std::function<void()> &f;
        ToolFlush(std::function<void()> &f_, std::function<void()> g) : f(f_) { f = std::move(g); }
        ~ToolFlush() { f = nullptr; }
    } tool_flush(before_tool_, flush_text);
    g4::ReplyStats r = llm_->reply(final, on_text, &reply_cancel_);
    ts.spec_tokens = r.n_spec_tokens;
    ts.stale_drafted = r.n_stale_drafted;
    ts.stale_accepted = r.n_stale_accepted;
    ts.n_tool_calls += (int)r.tool_calls.size();
    // the engine spends max_calls on yielded calls too and answers a call past it itself (llm
    // decision 0013): every call that stops here is one to hand over
    while (r.stop == g4::StopReason::ToolCall && !reply_cancel_) {
        const g4::ToolCall &c = r.tool_calls.back();
        std::string res;
        if (cfg_.yield_handler) {
            flush_text();
            res = cfg_.yield_handler(c);
        } else {
            res = "{\"error\": \"tool_raised\", \"message\": \"no handler for yielded calls\"}";
        }
        llm_->inject_tool_result(c.id, res, &reply_cancel_);
        r = llm_->continue_reply(on_text, &reply_cancel_);
        ts.n_tool_calls += (int)r.tool_calls.size();
    }
    if (tok_n > 0) token_ms_ = tok_sum / tok_n;   // for a turn whose first pieces all come at once
    ts.stop = stop_name(r.stop);
    flush_text();
    tts_push(turn, "", true);
    // the reply plays; the LLM decodes ahead meanwhile; a press ends it
    for (;;) {
        if (reply_cancel_) break;
        if (tts_done_turn_ == turn && sink_.idle()) break;
        if (!llm_->idle_work(&reply_cancel_)) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (reply_cancel_) {
        ts.interrupted = true;
        ts.heard = heard_text();
        if (!llm_->tool_results_owed()) llm_->truncate_last_reply(ts.heard, cfg_.cut_mark);
    }
    playback_stats(ts);
    if (on_turn) on_turn(ts);
}

// The turn's values that the speech and the playback give, once its audio has ended.
void Pipeline::playback_stats(TurnStats &ts) {
    const auto fa = sink_.first_audible();
    if (fa != Clock::time_point{}) ts.audible_ms = std::chrono::duration<double, std::milli>(fa - rel_).count();
    {
        std::lock_guard<std::mutex> l(tm_);
        if (t_tts_first_ != Clock::time_point{}) ts.tts_first_ms = std::chrono::duration<double, std::milli>(t_tts_first_ - rel_).count();
        ts.silence_trimmed_ms = trimmed_ms_;
        ts.tts_frame_ms = frame_n_ > 0 ? frame_sum_ / frame_n_ : -1;
    }
    ts.underruns = sink_.underruns();
    ts.done_ms = since_release();
}

// What the listener heard: whole sentences played, and of the sentence that was playing the
// share of its words that its played samples cover.
std::string Pipeline::heard_text() {
    const int64_t played = sink_.played();
    std::lock_guard<std::mutex> l(tm_);
    std::string out;
    // samples per byte of text, from the finished sentences (about 14 characters a second if none)
    double per_byte = 24000.0 / 14.0;
    {
        int64_t smp = 0, bytes = 0;
        // (a sentence that rendered nothing, e.g. only an emoji, has no rate)
        for (auto &sp : spans_) if (sp.end > sp.start) { smp += sp.end - sp.start; bytes += (int64_t)sp.text.size(); }
        if (bytes > 20) per_byte = (double)smp / bytes;
    }
    for (size_t si = 0; si < spans_.size(); si++) {
        const Span &sp = spans_[si];
        // what the splitter dropped after the sentence goes with it (spans_ and late_ are both in
        // the order of the reply's sentences)
        const std::string late = si < late_.size() ? late_[si] : "";
        // a sentence still being rendered: its whole length estimated (at least what exists)
        const int64_t end = sp.end >= 0 ? sp.end : sp.start + std::max<int64_t>(sp.cur, (int64_t)(per_byte * sp.text.size()));
        if (sp.end >= 0 && played >= end) { out += (out.empty() ? "" : " ") + sp.text + late; continue; }
        if (played > sp.start && end > sp.start) {
            std::vector<std::string> words;
            size_t i = 0;
            while (i < sp.text.size()) {
                size_t j = sp.text.find(' ', i);
                if (j == std::string::npos) j = sp.text.size();
                if (j > i) words.push_back(sp.text.substr(i, j - i));
                i = j + 1;
            }
            const size_t k = std::min(words.size(), (size_t)std::floor((double)(played - sp.start) / (double)(end - sp.start) * words.size()));
            for (size_t w = 0; w < k; w++) out += (out.empty() ? "" : " ") + words[w];
            if (k > 0 && k == words.size()) out += late;
        }
        break;
    }
    return out;
}

// ---------------------------------------------------------------- TTS thread

// Audio of span si of the turn to the sink; false once a press or a newer reply took over or the
// sink refused it. The turn's first block ends the boost (TTS back to one core, the LLM goes on).
bool Pipeline::put_audio(int turn, size_t si, bool boost, const float *x, int n, bool ends_first) {
    if (tts_cancel_ || turn != tts_turn_.load()) return false;   // a press or a newer reply
    if (cfg_.trim_leading_silence && gated_turn_ != turn) {
        // the reply's first samples are held until its speech begins: the first 10 ms above
        // -60 dBFS (the model's silence is near -80, a soft onset rises through -70); the audio
        // starts 30 ms before it, and at the latest after 400 ms (decision 0015)
        constexpr size_t kWin = 240, kPre = 720, kMax = 9600;
        if (gate_turn_ != turn) { gate_.clear(); gate_turn_ = turn; }
        gate_.insert(gate_.end(), x, x + n);
        size_t onset = std::string::npos;
        for (size_t i = 0; i + kWin <= gate_.size() && onset == std::string::npos; i += kWin) {
            double e = 0;
            for (size_t j = i; j < i + kWin; j++) e += (double)gate_[j] * gate_[j];
            if (e / kWin > 1e-6) onset = i;
        }
        if (onset == std::string::npos && gate_.size() < kMax) return true;   // held
        const size_t start = std::min(onset == std::string::npos ? kMax : (onset > kPre ? onset - kPre : 0), gate_.size());
        gated_turn_ = turn;
        std::vector<float> rest(gate_.begin() + (long)start, gate_.end());
        gate_.clear();
        { std::lock_guard<std::mutex> l(tm_); trimmed_ms_ = start / 24.0; }
        if (rest.empty()) return true;
        return put_audio(turn, si, boost, rest.data(), (int)rest.size(), ends_first);
    }
    {
        std::lock_guard<std::mutex> l(tm_);
        if (t_tts_first_ == Clock::time_point{}) t_tts_first_ = Clock::now();
    }
    const bool w = sink_.write(x, n);
    std::lock_guard<std::mutex> l(tm_);
    if (!first_done_ && ends_first && turn == tts_turn_.load()) {   // the first chunk is out (or refused)
        first_done_ = true;
        if (boost) tts_one_core();
        tcv_.notify_all();
    }
    if (!w) return false;
    if (si < spans_.size()) spans_[si].cur += n;
    return true;
}

// A sentence ended while its samples were held for the speech's onset (none came, e.g. a very
// short one): they are played as they are.
void Pipeline::flush_gate(int turn, size_t si) {
    if (!cfg_.trim_leading_silence || gated_turn_ == turn || gate_turn_ != turn || gate_.empty()) return;
    gated_turn_ = turn;
    std::vector<float> held;
    held.swap(gate_);
    put_audio(turn, si, false, held.data(), (int)held.size(), true);
}

// A sentence with nothing to say once normalized (e.g. only an emoji) is skipped, not an error.
bool Pipeline::speakable(const std::string &text) const {
    try {
        return !p40::prepare_text_prompt(tts_->normalize ? tts_->normalize(text) : text, nullptr).empty();
    } catch (const std::exception &) {
        return true;   // the failure is the one to report
    }
}

// A sentence of the reply while it is incomplete (decision 0014): its speech starts on the words it
// has and goes on as they come; a later sentence only once the audio queued before it runs short.
// The first sentence's first frames are made on all cores while the LLM waits (as the first
// chunk of decision 0002) until 250 ms of audio are queued, which gives the audio a lead. Then, while
// the LLM decodes, a frame takes about 65 ms on the TTS core (80 ms of audio) and an extension
// (the rows of all frames made so far again) 40 to 130 ms, so the utterance is extended only when
// its speech comes near the end of the text it has: its position is estimated at kBytesPerFrame
// bytes of normalized text a frame (fast speech), and within kMarginBytes of the end it is
// extended to the newest text. The completed sentence (the next item that is not grow) is taken
// at once, and the rest renders as any sentence. If no text came by the time the speech reaches
// kLastBytes before its end, it waits for more (the reply's text outruns speech about three
// times, so it waits only if the LLM stops).
void Pipeline::speak_growing(const TtsItem &first) {
    auto norm = [&](const std::string &t) { return tts_->normalize ? tts_->normalize(t) : t; };
    auto spoken = [&](const p40::Utterance &u) { return (int)(u.stats.frames * kBytesPerFrame); };
    auto cancelled = [&] { return tts_cancel_ || first.turn != tts_turn_.load(); };
    std::string text = first.text;   // the newest text of the sentence
    size_t tail = first.tail;        // its bytes that are a word still being written
    auto whole = [&] { return text.substr(0, text.size() - tail); };   // without them
    bool complete = false;
    size_t si = 0;
    // under tm_: the newest text from the queue; an end item (the reply stopped without
    // completing it, only after a press) leaves the text as it is, complete
    auto take = [&] {
        while (!complete && !tq_.empty() && tq_.front().turn == first.turn) {
            const TtsItem &f = tq_.front();
            if (f.end) { text = whole(); tail = 0; complete = true; break; }   // no half word is spoken
            text = f.text; tail = f.tail; complete = !f.grow;
            tq_.pop_front();
        }
        if (si < spans_.size()) spans_[si].text = whole();
    };
    bool boost = false, later = false;
    {
        std::lock_guard<std::mutex> l(tm_);
        spans_.push_back({whole(), sink_.written(), -1, 0});
        si = spans_.size() - 1;
        take();
        later = first_done_;
        boost = cfg_.tts_boost && !first_done_;
    }
    // a later sentence (the first one's audio is out): taken whole if it completes before the
    // audio queued ahead of it falls below kGrowQueue (a start on one core takes about 100 ms)
    if (later) {
        constexpr int64_t kGrowQueue = Sink::kRate / 2;
        std::unique_lock<std::mutex> l(tm_);
        while (!complete && !cancelled() && sink_.written() - sink_.played() > kGrowQueue) {
            tcv_.wait_for(l, std::chrono::milliseconds(10));
            take();
        }
    }
    // the boost ends (TTS on one core, the LLM goes on) after kBoostFrames frames, or at the end
    auto end_boost = [&] {
        std::lock_guard<std::mutex> l(tm_);
        if (boost) tts_one_core();
        boost = false;
        if (!first_done_ && first.turn == tts_turn_.load()) { first_done_ = true; tcv_.notify_all(); }
    };
    if (boost) tts_->set_threads(4);
    bool ok = true;
    std::vector<float> buf(1920);
    try {
        std::unique_ptr<p40::Utterance> u;
        std::string have;   // the utterance's text (normalized) while it is partial
        size_t open = 0;    // the bytes of the tail it was made from
        int stop = 0;       // the speech waits for text here (have's bytes)
        auto set_stop = [&] {
            open = tail;
            stop = (int)have.size() - kLastBytes;
            if (tail > 0) stop = std::min(stop, (int)norm(whole()).size());
        };
        // nothing to say yet (e.g. only an emoji): wait for more text
        for (;;) {
            if (cancelled()) { ok = false; break; }
            if (complete) { u = tts_->start(text, noise_); break; }
            have = norm(text);
            set_stop();
            if (!p40::prepare_text_prompt(have, nullptr).empty()) { u = tts_->start_partial(have, noise_); break; }
            std::unique_lock<std::mutex> l(tm_);
            tcv_.wait_for(l, std::chrono::milliseconds(10));
            take();
        }
        bool partial = ok && !complete;
        std::string in_u = have;   // the text the utterance has
        while (ok) {
            if (partial) {
                std::unique_lock<std::mutex> l(tm_);
                for (;;) {
                    take();
                    if (complete || cancelled()) break;
                    const int at = spoken(*u);
                    if (at < stop - (kMarginBytes - kLastBytes)) break;   // far enough from its end
                    const std::string now = norm(text);
                    if (now.size() > have.size()) { have = now; set_stop(); break; }   // more text: extend
                    // the open word was complete as it was: the same text, spoken to its end
                    if (tail != open && now == have) set_stop();
                    if (at < stop) break;                               // not at its end yet
                    tcv_.wait_for(l, std::chrono::milliseconds(10));    // wait for text
                }
            }
            if (cancelled()) { ok = false; break; }
            if (partial && complete) { u->extend(norm(text), true); partial = false; }
            else if (partial && have != in_u) { u->extend(have, false); in_u = have; }
            const auto f0 = Clock::now();
            const int n = u->next(buf.data());
            if (n == 0) break;
            if (!boost) frame_time(ms_since(f0));
            ok = put_audio(first.turn, si, false, buf.data(), n, false);
            if (boost && (sink_.written() - sink_.played() >= kBoostLead || u->stats.frames >= kBoostFrames)) end_boost();
        }
    } catch (const std::exception &e) {
        ok = true;   // the sentence ends at what it wrote, as in tts_loop
        if (on_error && speakable(text)) on_error(std::string("tts: ") + e.what());
        std::lock_guard<std::mutex> l(tm_);
        if (!complete) drop_growing_ = first.turn;   // its later versions are not spoken again
    }
    if (ok) flush_gate(first.turn, si);
    end_boost();
    std::lock_guard<std::mutex> l(tm_);
    if (ok && si < spans_.size()) spans_[si].end = spans_[si].start + spans_[si].cur;
}

void Pipeline::tts_loop() {
    pin_self(cfg_.tts_first_cpu);
    if (cfg_.tts_rt_priority > 0) set_realtime(cfg_.tts_rt_priority);
    std::vector<float> buf(1920);
    for (;;) {
        TtsItem item{0, "", false};
        {
            std::unique_lock<std::mutex> l(tm_);
            // m_ is never taken here: do_reply takes tm_ while it holds m_ (stop_ is atomic)
            tcv_.wait(l, [&] {
                return stop_ || !voice_request_.empty() || !tq_.empty();
            });
            if (stop_) return;
            if (!voice_request_.empty()) {
                // switch between sentences: TTS is idle here and only this thread uses it
                const std::string v = std::move(voice_request_), lang = std::move(lang_request_);
                voice_request_.clear(); lang_request_.clear();
                l.unlock();
                try {
                    if (!lang.empty() && lang != cfg_.language) {
                        // another language: its model, loaded before the old one is freed (no
                        // utterance of the old one is alive here), so a failure keeps the old one
                        std::unique_ptr<p40::Synth> next = make_tts(lang);
                        next->set_voice(v);
                        tts_ = std::move(next);
                        cfg_.language = lang;
                    } else {
                        tts_->set_voice(v);
                    }
                    cfg_.voice = v;
                    if (on_voice) on_voice(v, cfg_.language);
                } catch (const std::exception &e) {
                    if (on_error) on_error("voice " + v + ": " + e.what() + " (the voice stays " + cfg_.voice + ", " + cfg_.language + ")");
                }
                continue;
            }
            item = tq_.front(); tq_.pop_front();
        }
        if (item.turn != tts_turn_.load() || tts_cancel_) {
            if (item.end) tts_done_turn_ = item.turn;
            continue;
        }
        if (item.end) { tts_done_turn_ = item.turn; continue; }
        if (item.turn == drop_growing_) {   // the rest of a growing sentence that failed
            if (!item.grow) drop_growing_ = -1;
            continue;
        }
        if (item.grow) { speak_growing(item); continue; }
        std::unique_ptr<p40::Utterance> u;
        size_t si = 0;
        bool boost = false;
        {
            std::lock_guard<std::mutex> l(tm_);
            spans_.push_back({item.text, sink_.written(), -1, 0});
            si = spans_.size() - 1;
            boost = cfg_.tts_boost && !first_done_;
        }
        bool ok = true;
        try {
            if (boost) tts_->set_threads(4);
            u = tts_->start(item.text, noise_);
            // with the boost, its end (and the LLM's wait) comes with the lead, not the first block
            auto put = [&](const float *x, int n) { return put_audio(item.turn, si, boost, x, n, !boost); };
            while (ok) {
                const auto f0 = Clock::now();
                int n = u->next(buf.data());
                if (n == 0) break;
                if (!boost) frame_time(ms_since(f0));
                ok = put(buf.data(), n);
                if (boost && (sink_.written() - sink_.played() >= kBoostLead || u->stats.frames >= kBoostFrames)) {
                    std::lock_guard<std::mutex> l(tm_);
                    tts_one_core();
                    if (!first_done_ && item.turn == tts_turn_.load()) { first_done_ = true; tcv_.notify_all(); }
                    boost = false;
                }
            }
        } catch (const std::exception &e) {
            // the sentence ends at what it wrote (nothing, if it did not start), so that the heard
            // text goes on past it to the sentences that follow
            ok = true;
            if (on_error && speakable(item.text)) on_error(std::string("tts: ") + e.what());
        }
        if (ok) flush_gate(item.turn, si);
        std::lock_guard<std::mutex> l(tm_);
        if (boost) tts_one_core();   // a boost that ended with the sentence
        if (!first_done_ && item.turn == tts_turn_.load()) {   // the LLM goes on
            first_done_ = true;
            tcv_.notify_all();
        }
        if (ok && si < spans_.size()) spans_[si].end = spans_[si].start + spans_[si].cur;
    }
}

}  // namespace vp
