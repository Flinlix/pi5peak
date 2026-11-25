// Persistent pinned thread pool. A job runs the same function on n threads (SPMD,
// like an OpenMP parallel region); inside it threads synchronize with barrier().
// Idle workers spin briefly, then sleep on a futex so an idle voice pipeline burns no CPU.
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

private:
    void worker(int id);
    int first_cpu_ = 0;
    int n_;
    std::vector<std::thread> threads_;
    const std::function<void(int, int)> *job_ = nullptr;
    int job_n_ = 0;
    alignas(64) std::atomic<uint32_t> gen_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> bar_count_{0};
    alignas(64) std::atomic<uint32_t> bar_gen_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
};

}  // namespace g4
