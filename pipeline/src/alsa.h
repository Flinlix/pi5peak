// ALSA playback and capture, configured from the adapter (device names, rate, channels, the
// capture channel that carries speech, period sizes).
#pragma once
#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "sink.h"

namespace vp {

struct PlaybackConfig {
    std::string device = "default";
    int channels = 1;          // the mono reply is copied to every channel
    int period_ms = 10;
    int periods = 3;           // device buffer = periods x period (the output latency floor)
};

// Plays 24 kHz mono. The device runs continuously (silence while nothing is queued), so a
// reply starts within one buffer, and played() follows the device's own delay report.
// An error the device does not recover from (e.g. an unplugged USB device) goes to on_error
// (from the sink's thread) and ends playback: writes are refused and the sink is idle.
class AlsaSink : public Sink {
public:
    explicit AlsaSink(const PlaybackConfig &c, std::function<void(const std::string &)> on_error = nullptr);
    ~AlsaSink() override;
    bool write(const float *pcm, int n) override;
    void drop() override;
    void start_turn() override;
    int64_t written() const override;
    int64_t played() const override;
    Clock::time_point first_audible() const override;
    bool idle() const override;
    int underruns() const override;

private:
    void run();
    int64_t played_locked() const;
    PlaybackConfig cfg_;
    std::function<void(const std::string &)> on_error_;
    void *pcm_ = nullptr;      // snd_pcm_t
    int period_ = 0;
    mutable std::mutex m_;
    std::deque<float> q_;      // queued reply samples
    int64_t written_ = 0;      // reply samples accepted this turn
    int64_t consumed_ = 0;     // reply samples handed to the device this turn
    int64_t dev_frames_ = 0;   // frames handed to the device in total
    // device frame index at which reply sample `consumed` was written: (dev_frame, reply_sample)
    std::deque<std::pair<int64_t, int64_t>> marks_;
    int64_t dev_played_ = 0;   // device frames that left the speaker (written - delay)
    Clock::time_point first_{};
    bool dropped_ = false;     // after drop(): writes refused, played() stays where the drop found it
    bool drop_req_ = false;    // the writer thread drops the device's buffer before its next write
    int64_t drop_played_ = 0;
    bool failed_ = false;      // the device failed for good
    bool gap_ = false;         // a period of this turn was filled up with silence
    int underruns_ = 0;        // times the reply went on after such a gap
    std::atomic<uint64_t> epoch_{0};
    std::atomic<bool> stop_{false};
    std::thread th_;
};

struct CaptureConfig {
    std::string device = "default";
    int rate = 16000;          // must be 16000 (use a plug device to convert)
    int channels = 1;
    int speech_channel = 0;    // which channel holds the speech (a beamformed one on mic arrays)
    int period_ms = 20;
};

// Reads 16 kHz audio and hands the speech channel (float, mono) to on_audio, from its thread.
// An error the device does not recover from goes to on_error and ends the capture.
class AlsaSource {
public:
    AlsaSource(const CaptureConfig &c, std::function<void(const float *, int)> on_audio,
               std::function<void(const std::string &)> on_error = nullptr);
    ~AlsaSource();

private:
    void run();
    CaptureConfig cfg_;
    std::function<void(const float *, int)> on_audio_;
    std::function<void(const std::string &)> on_error_;
    void *pcm_ = nullptr;
    std::atomic<bool> stop_{false};
    std::thread th_;
};

}  // namespace vp
