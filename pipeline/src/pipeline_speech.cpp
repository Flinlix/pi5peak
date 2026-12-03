#include "pipeline_internal.h"

#include "p40/normalize.h"
#include "sentences.h"
#include "wake.h"

namespace vp {

// ---------------------------------------------------------------- TTS thread

// Audio of span si of the turn to the sink; false once a press or a newer reply took over or the
// sink refused it. With ends_first, the turn's first block lets the LLM go on.
bool Pipeline::put_audio(int turn, size_t si, const float *x, int n, bool ends_first) {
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
        return put_audio(turn, si, rest.data(), (int)rest.size(), ends_first);
    }
    {
        std::lock_guard<std::mutex> l(tm_);
        if (t_tts_first_ == Clock::time_point{}) t_tts_first_ = Clock::now();
    }
    const bool w = sink_.write(x, n);
    std::lock_guard<std::mutex> l(tm_);
    if (!first_done_ && ends_first && turn == tts_turn_.load()) {   // the first chunk is out (or refused)
        first_done_ = true;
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
    put_audio(turn, si, held.data(), (int)held.size(), true);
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
            ok = put_audio(first.turn, si, buf.data(), n, false);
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
            auto put = [&](const float *x, int n) { return put_audio(item.turn, si, x, n, !boost); };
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
