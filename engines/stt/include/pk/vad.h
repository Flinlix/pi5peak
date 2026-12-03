// End of speech from frame energy (20 ms frames): a frame is speech when it is 10 dB above the
// tracked noise floor and above -60 dBFS, or above -35 dBFS. Online, so a push-to-talk stream can tell while the
// button is still held that the speaker has stopped (the transcript can then be computed early).
#pragma once
#include <cstdint>

namespace stt {

class EnergyVad {
public:
    void push(const float *x, int n);
    void reset() { *this = EnergyVad(); }
    int64_t samples() const { return n_; }
    bool any_speech() const { return last_speech_end_ > 0; }
    int64_t speech_end() const { return last_speech_end_; }       // sample after the last speech frame
    int64_t silence_samples() const { return n_ - last_speech_end_; }   // since then
    static constexpr int kFrame = 320;

private:
    void frame(double energy_db);
    int64_t n_ = 0, frames_ = 0, last_speech_end_ = 0;
    double acc_ = 0;
    int fill_ = 0;
    double floor_ = 0;
};

}  // namespace stt
