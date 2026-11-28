#include "alsa.h"

#include <alsa/asoundlib.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vp {

namespace {
snd_pcm_t *open_pcm(const std::string &dev, snd_pcm_stream_t dir, int rate, int ch, int period, int periods) {
    snd_pcm_t *p = nullptr;
    int e = snd_pcm_open(&p, dev.c_str(), dir, 0);
    if (e < 0) throw std::runtime_error("alsa: cannot open " + dev + ": " + snd_strerror(e));
    snd_pcm_hw_params_t *hw;
    snd_pcm_hw_params_alloca(&hw);
    snd_pcm_hw_params_any(p, hw);
    auto check = [&](int r, const char *what) {
        if (r < 0) { snd_pcm_close(p); throw std::runtime_error(std::string("alsa: ") + dev + ": " + what + ": " + snd_strerror(r)); }
    };
    check(snd_pcm_hw_params_set_access(p, hw, SND_PCM_ACCESS_RW_INTERLEAVED), "interleaved access");
    check(snd_pcm_hw_params_set_format(p, hw, SND_PCM_FORMAT_S16_LE), "S16_LE");
    check(snd_pcm_hw_params_set_channels(p, hw, ch), "channels");
    unsigned r = rate;
    check(snd_pcm_hw_params_set_rate(p, hw, r, 0), ("rate " + std::to_string(rate) + " (use a plug device to convert)").c_str());
    snd_pcm_uframes_t ps = period, bs = (snd_pcm_uframes_t)period * periods;
    check(snd_pcm_hw_params_set_period_size_near(p, hw, &ps, nullptr), "period size");
    check(snd_pcm_hw_params_set_buffer_size_near(p, hw, &bs), "buffer size");
    check(snd_pcm_hw_params(p, hw), "hw params");
    return p;
}
}  // namespace

// ---------------------------------------------------------------- playback

AlsaSink::AlsaSink(const PlaybackConfig &c, std::function<void(const std::string &)> on_error) : cfg_(c), on_error_(std::move(on_error)) {
    period_ = kRate * cfg_.period_ms / 1000;
    snd_pcm_t *p = open_pcm(cfg_.device, SND_PCM_STREAM_PLAYBACK, kRate, cfg_.channels, period_, cfg_.periods);
    pcm_ = p;
    snd_pcm_uframes_t bs = 0, ps = 0;
    snd_pcm_get_params(p, &bs, &ps);
    period_ = (int)ps;
    th_ = std::thread([this] { run(); });
}

AlsaSink::~AlsaSink() {
    stop_ = true;
    if (th_.joinable()) th_.join();
    if (pcm_) snd_pcm_close((snd_pcm_t *)pcm_);
}

void AlsaSink::run() {
    // the device's feeder at a real-time priority when allowed (RLIMIT_RTPRIO, e.g. LimitRTPRIO=
    // in a systemd unit): it does little, but a period it writes late is heard (decision 0033)
    sched_param sp{};
    sp.sched_priority = 10;
    pthread_setschedparam(pthread_self(), SCHED_RR, &sp);   // else it runs at the pipeline's nice value
    snd_pcm_t *p = (snd_pcm_t *)pcm_;
    std::vector<int16_t> buf((size_t)period_ * cfg_.channels);
    // frames of buf the device has taken: a period is filled (and its reply samples counted as
    // consumed) only once the last one is written whole, so that an underrun or a short write
    // repeats the rest of it instead of skipping it (played() would run ahead of the speaker)
    int done = period_;
    while (!stop_) {
        int n_reply = 0;
        bool do_drop = false;
        { std::lock_guard<std::mutex> l(m_); do_drop = drop_req_; drop_req_ = false; }
        if (do_drop) {   // the device's own buffer goes too (on this thread: no call races writei)
            snd_pcm_drop(p);
            snd_pcm_prepare(p);
            done = period_;   // the rest of a period of the dropped reply goes with it
        }
        if (done == period_) {
            done = 0;
            std::lock_guard<std::mutex> l(m_);
            n_reply = (int)std::min<size_t>(q_.size(), (size_t)period_);
            if (n_reply > 0 && gap_) { underruns_++; gap_ = false; }   // the reply went on after a gap
            if (n_reply > 0) {
                if (first_ == Clock::time_point{}) {
                    snd_pcm_sframes_t d = 0;
                    if (snd_pcm_delay(p, &d) < 0) d = 0;
                    first_ = Clock::now() + std::chrono::microseconds((int64_t)(1e6 * d / kRate));
                }
                marks_.push_back({dev_frames_, consumed_});
            }
            for (int i = 0; i < period_; i++) {
                float v = i < n_reply ? q_[i] : 0.f;   // silence keeps the device running
                int16_t s = (int16_t)std::lrint(std::max(-1.f, std::min(1.f, v)) * 32767.f);
                for (int c = 0; c < cfg_.channels; c++) buf[(size_t)i * cfg_.channels + c] = s;
            }
            q_.erase(q_.begin(), q_.begin() + n_reply);
            consumed_ += n_reply;
            if (consumed_ > 0 && n_reply < period_) gap_ = true;   // ran dry (or the reply ended)
        }
        snd_pcm_sframes_t w = snd_pcm_writei(p, buf.data() + (size_t)done * cfg_.channels, (snd_pcm_uframes_t)(period_ - done));
        if (w < 0) {
            // recover handles an underrun, a suspend and a signal (the same frames are written
            // again); anything else (e.g. -ENODEV) would fail again at once, so playback ends with its cause
            const int e = snd_pcm_recover(p, (int)w, 1);
            if (e >= 0) continue;
            {
                std::lock_guard<std::mutex> l(m_);
                failed_ = true;
                q_.clear();
                written_ = consumed_;
            }
            if (on_error_) on_error_("alsa: playback on " + cfg_.device + " failed: " + snd_strerror(e) + " (playback stopped)");
            return;
        }
        done += (int)w;
        snd_pcm_sframes_t d = 0;
        if (snd_pcm_delay(p, &d) < 0) d = 0;
        std::lock_guard<std::mutex> l(m_);
        dev_frames_ += w;
        dev_played_ = dev_frames_ - d;
    }
}

bool AlsaSink::write(const float *pcm, int n) {
    const uint64_t ep = epoch_.load();
    for (;;) {
        {
            std::lock_guard<std::mutex> l(m_);
            if (epoch_.load() != ep || dropped_ || failed_) return false;
            if (q_.size() < (size_t)kRate * 2) {
                q_.insert(q_.end(), pcm, pcm + n);
                written_ += n;
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

void AlsaSink::drop() {
    std::lock_guard<std::mutex> l(m_);
    drop_played_ = played_locked();   // as of the last write (at most one period old)
    dropped_ = true;
    drop_req_ = true;
    epoch_.fetch_add(1);
    q_.clear();
    written_ = consumed_;
}

void AlsaSink::start_turn() {
    std::lock_guard<std::mutex> l(m_);
    q_.clear();
    written_ = consumed_ = 0;
    marks_.clear();
    first_ = Clock::time_point{};
    dropped_ = false;
    gap_ = false;
    underruns_ = 0;
}

int64_t AlsaSink::written() const { std::lock_guard<std::mutex> l(m_); return written_; }

int64_t AlsaSink::played() const {
    std::lock_guard<std::mutex> l(m_);
    return dropped_ ? drop_played_ : played_locked();
}

int64_t AlsaSink::played_locked() const {
    // the newest mark at or before the device's play position, plus the frames since it
    int64_t best = 0;
    for (auto &mk : marks_) {
        if (mk.first > dev_played_) break;
        best = std::min(consumed_, mk.second + (dev_played_ - mk.first));
    }
    return std::min(best, written_);
}

Clock::time_point AlsaSink::first_audible() const { std::lock_guard<std::mutex> l(m_); return first_; }

bool AlsaSink::idle() const {
    std::lock_guard<std::mutex> l(m_);
    return failed_ || (dropped_ ? drop_played_ : played_locked()) >= written_;
}

int AlsaSink::underruns() const { std::lock_guard<std::mutex> l(m_); return underruns_; }

// ---------------------------------------------------------------- capture

AlsaSource::AlsaSource(const CaptureConfig &c, std::function<void(const float *, int)> on_audio,
                       std::function<void(const std::string &)> on_error)
    : cfg_(c), on_audio_(std::move(on_audio)), on_error_(std::move(on_error)) {
    if (cfg_.rate != 16000) throw std::runtime_error("capture: the rate must be 16000 (use a plug device to convert)");
    if (cfg_.speech_channel < 0 || cfg_.speech_channel >= cfg_.channels) throw std::runtime_error("capture: speech_channel must be below channels");
    pcm_ = open_pcm(cfg_.device, SND_PCM_STREAM_CAPTURE, cfg_.rate, cfg_.channels, cfg_.rate * cfg_.period_ms / 1000, 4);
    th_ = std::thread([this] { run(); });
}

AlsaSource::~AlsaSource() {
    stop_ = true;
    if (th_.joinable()) th_.join();
    if (pcm_) snd_pcm_close((snd_pcm_t *)pcm_);
}

void AlsaSource::run() {
    snd_pcm_t *p = (snd_pcm_t *)pcm_;
    const int period = cfg_.rate * cfg_.period_ms / 1000;
    std::vector<int16_t> buf((size_t)period * cfg_.channels);
    std::vector<float> mono(period);
    snd_pcm_start(p);
    while (!stop_) {
        snd_pcm_sframes_t r = snd_pcm_readi(p, buf.data(), period);
        if (r < 0) {
            const int e = snd_pcm_recover(p, (int)r, 1);   // as for playback: only some errors recover
            if (e >= 0) continue;
            if (on_error_) on_error_("alsa: capture on " + cfg_.device + " failed: " + snd_strerror(e) + " (capture stopped)");
            return;
        }
        for (int i = 0; i < r; i++) mono[i] = buf[(size_t)i * cfg_.channels + cfg_.speech_channel] / 32768.f;
        on_audio_(mono.data(), (int)r);
    }
}

}  // namespace vp
