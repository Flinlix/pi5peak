// Persistent pinned thread pool: run(nth, fn) runs fn(tid, nth) on threads 0..nth-1 (the caller is
// thread 0). Workers spin briefly between jobs, then sleep on a futex so an idle engine burns no CPU.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace common {

class ThreadPool {
public:
    explicit ThreadPool(int n_threads, int first_cpu = 0);
    ~ThreadPool();
    int size() const { return n_; }
    void run(int nth, const std::function<void(int, int)> &fn);
    // The workers spinning after the jobs so far sleep at once instead of after 2 ms (another
    // engine's work follows on their cores); the next run() wakes them as usual.
    void park() { park_.fetch_add(1, std::memory_order_relaxed); }
    // Split [0, n) into nth contiguous parts, aligned to `align`; returns part tid.
    static void split(int n, int tid, int nth, int align, int &a, int &b) {
        int units = (n + align - 1) / align;
        int ua = (int)((long)units * tid / nth), ub = (int)((long)units * (tid + 1) / nth);
        a = std::min(n, ua * align); b = std::min(n, ub * align);
    }

private:
    void worker(int id);
    void end();   // the workers stop and are joined
    int n_;
    std::vector<std::thread> threads_;
    const std::function<void(int, int)> *job_ = nullptr;
    alignas(64) std::atomic<uint32_t> gen_{0};   // (counter << 4) | nth
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint32_t> park_{0};
};

}  // namespace common
