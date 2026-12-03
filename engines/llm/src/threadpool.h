// Persistent pinned thread pool. A job runs the same function on n threads (SPMD,
// like an OpenMP parallel region); inside it threads synchronize with barrier().
// A worker spins for 2 ms after the last job it took part in, then sleeps on its own futex, and
// is woken only for a job it takes part in: an idle voice pipeline burns no CPU, and a worker
// left out of the jobs (the LLM decoding on 3 of 4 threads) leaves its core to others (decision 0016).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace g4 {

class ThreadPool {
public:
    explicit ThreadPool(int n_threads, int first_cpu = 0);  // at most 15; thread i runs on core first_cpu + i
    ~ThreadPool();
    int size() const { return n_; }
    // Run fn(tid, nth) on threads 0..nth-1 (the caller is thread 0). Blocks until all return.
    void run(int nth, const std::function<void(int, int)> &fn);
    // Barrier among the nth threads of the current job.
    void barrier();
    // The workers spinning after the jobs so far sleep at once instead of after 2 ms (another
    // engine's work follows on their cores); the next run() wakes them as usual.
    void park() { park_.fetch_add(1, std::memory_order_relaxed); }

private:
    void worker(int id);
    void end();   // the workers stop and are joined
    int first_cpu_ = 0;
    int n_;
    std::vector<std::thread> threads_;
    const std::function<void(int, int)> *job_ = nullptr;
    int job_n_ = 0;
    alignas(64) std::atomic<uint32_t> gen_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> bar_count_{0};
    alignas(64) std::atomic<uint32_t> bar_gen_{0};
    alignas(64) std::atomic<uint32_t> sleeping_{0};   // bit i: worker i sleeps on wake_[i]
    struct alignas(64) Wake { std::atomic<uint32_t> v{0}; };
    Wake wake_[16];
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint32_t> park_{0};
};

}  // namespace g4
