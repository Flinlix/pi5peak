// Where reply audio goes: 24 kHz mono float frames from TTS. A sink plays in real time, knows
// how much was heard (for cutting the unheard reply from the LLM context) and when the first
// sample became audible (write time + device delay).
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace vp {

using Clock = std::chrono::steady_clock;

class Sink {
public:
    virtual ~Sink() = default;
    // Queue samples; blocks while more than about `max_ahead` seconds are queued. Returns false
    // if the sink was dropped meanwhile (the samples were discarded).
    virtual bool write(const float *pcm, int n) = 0;
    // Stop at once and discard everything queued (a push-to-talk press).
    virtual void drop() = 0;
    // A new reply begins: counters restart at 0.
    virtual void start_turn() = 0;
    virtual int64_t written() const = 0;
    virtual int64_t played() const = 0;    // samples that reached the listener
    // The time the first sample of this turn was (or will be) audible; epoch if none yet.
    virtual Clock::time_point first_audible() const = 0;
    virtual bool idle() const { return played() >= written(); }
    // Times this turn's playback ran dry and then went on (goal 3: never run dry).
    virtual int underruns() const { return 0; }
    static constexpr int kRate = 24000;
};

// Plays into nothing at the real rate (benchmarks): position from the clock, pausing when
// the queue runs dry; `delay_ms` models a device's output latency.
class NullSink : public Sink {
public:
    explicit NullSink(double delay_ms = 0, double max_ahead_s = 2.0) : delay_ms_(delay_ms), max_ahead_(max_ahead_s) {}
    bool write(const float *pcm, int n) override;
    void drop() override;
    void start_turn() override;
    int64_t written() const override;
    int64_t played() const override;
    Clock::time_point first_audible() const override;
    int underruns() const override;

private:
    int64_t played_locked(Clock::time_point now) const;
    mutable std::mutex m_;
    double delay_ms_, max_ahead_;
    int64_t written_ = 0;
    int64_t base_ = 0;                 // samples played before seg_start_
    Clock::time_point seg_start_{};    // when the current run of playback started
    bool running_ = false;
    Clock::time_point first_{};
    std::atomic<uint64_t> epoch_{0};   // bumped by drop()
    bool dropped_ = false;             // writes are refused from drop() until start_turn()
    int underruns_ = 0;
};

}  // namespace vp
