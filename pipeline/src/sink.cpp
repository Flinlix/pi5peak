#include "sink.h"

#include <algorithm>
#include <thread>

namespace vp {

int64_t NullSink::played_locked(Clock::time_point now) const {
    if (!running_) return base_;
    const double s = std::chrono::duration<double>(now - seg_start_).count();
    return std::min<int64_t>(written_, base_ + (int64_t)std::max(0.0, s * kRate));
}

bool NullSink::write(const float *, int n) {
    const uint64_t ep = epoch_.load();
    for (;;) {
        {
            std::lock_guard<std::mutex> l(m_);
            if (epoch_.load() != ep || dropped_) return false;
            const auto now = Clock::now();
            const int64_t p = played_locked(now);
            if (written_ - p <= (int64_t)(max_ahead_ * kRate)) {
                if (!running_ || p >= written_) {
                    // (re)start: the device was idle or ran dry
                    if (running_ && written_ > 0) underruns_++;
                    base_ = p;
                    seg_start_ = now + std::chrono::microseconds((int64_t)(delay_ms_ * 1000));
                    running_ = true;
                    if (written_ == 0) first_ = seg_start_;
                }
                written_ += n;
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

void NullSink::drop() {
    std::lock_guard<std::mutex> l(m_);
    epoch_.fetch_add(1);
    base_ = played_locked(Clock::now());
    written_ = base_;
    running_ = false;
    dropped_ = true;
}

void NullSink::start_turn() {
    std::lock_guard<std::mutex> l(m_);
    written_ = base_ = 0;
    running_ = false;
    dropped_ = false;
    first_ = Clock::time_point{};
    underruns_ = 0;
}

int64_t NullSink::written() const { std::lock_guard<std::mutex> l(m_); return written_; }
int64_t NullSink::played() const { std::lock_guard<std::mutex> l(m_); return played_locked(Clock::now()); }
Clock::time_point NullSink::first_audible() const { std::lock_guard<std::mutex> l(m_); return first_; }
int NullSink::underruns() const { std::lock_guard<std::mutex> l(m_); return underruns_; }

}  // namespace vp
