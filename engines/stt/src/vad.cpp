#include "pk/vad.h"

#include <cmath>

namespace stt {

void EnergyVad::push(const float *x, int n) {
    for (int i = 0; i < n; i++) {
        acc_ += (double)x[i] * x[i];
        if (++fill_ == kFrame) {
            n_ += kFrame;
            frame(10.0 * std::log10(acc_ / kFrame + 1e-12));
            acc_ = 0; fill_ = 0;
        }
    }
}

void EnergyVad::frame(double e) {
    // the floor follows drops at once; it rises only with frames near it (noise that got
    // louder), never with speech, so long continuous speech cannot pull it up
    if (frames_++ == 0 || e < floor_) floor_ = e;
    else if (e < floor_ + 6.0) floor_ += 0.02 * (e - floor_);
    else floor_ += 0.002;   // 0.1 dB per second: a level change that never settles is noise after all
    // speech: well above the noise floor, or loud in absolute terms (speech from the very first
    // frame, before any floor is known)
    if ((e > -60.0 && e > floor_ + 10.0) || e > -35.0) last_speech_end_ = n_;
}

}  // namespace stt
