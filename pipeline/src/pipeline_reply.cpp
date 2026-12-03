#include "pipeline_internal.h"

#include "p40/normalize.h"
#include "sentences.h"
#include "wake.h"

namespace vp {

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
    if (partials_off_) return;
    bool changed = false;
    const int before = stream_->stats.partials;
    const double ms_before = stream_->stats.ms_partials;
    try {
        changed = pushed_ >= partial_due_ && stream_->step();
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
            } else if (partial_at_ - hf_text_at_ >= (int64_t)(cfg_.vad_unchanged_ms ? cfg_.vad_unchanged_ms : cfg_.vad_end_ms) * 16) {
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

}  // namespace vp
