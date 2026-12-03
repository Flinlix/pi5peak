#include "common/threadpool.h"

#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <stdexcept>

namespace common {

static void futex_wait(std::atomic<uint32_t> *a, uint32_t v) {
    syscall(SYS_futex, (uint32_t *)a, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
}
static void futex_wake(std::atomic<uint32_t> *a) {
    syscall(SYS_futex, (uint32_t *)a, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
}
static void pin(int cpu) {
    if (cpu < 0) return;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu % (int)std::thread::hardware_concurrency(), &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

ThreadPool::ThreadPool(int n, int first_cpu) : n_(n) {
    if (n < 1 || n > 15) throw std::runtime_error("thread pool: 1..15 threads");
    try {
        for (int i = 1; i < n; i++)
            threads_.emplace_back([this, i, first_cpu] { pin(first_cpu < 0 ? -1 : first_cpu + i); worker(i); });
    } catch (...) {   // one could not start: no destructor runs, and a thread not joined would end the process
        end();
        throw;
    }
}

ThreadPool::~ThreadPool() { end(); }

void ThreadPool::end() {
    stop_.store(true);
    gen_.fetch_add(16);
    futex_wake(&gen_);
    for (auto &t : threads_) t.join();
}

void ThreadPool::worker(int id) {
    // from the generation the pool was made with (0), not the current one: a worker that starts
    // after the destructor (or a first run) changed gen_ must still see that change
    uint32_t seen = 0, parked = 0;
    for (;;) {
        uint32_t g;
        auto t0 = std::chrono::steady_clock::now();
        int spins = 0;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (++spins < 2000) { __asm__ volatile("yield"); continue; }
            spins = 0;
            // park() since the last job began, or 2 ms without a job
            if (park_.load(std::memory_order_relaxed) != parked || std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(2)) {
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                if (gen_.load(std::memory_order_seq_cst) == seen) futex_wait(&gen_, seen);
                sleepers_.fetch_sub(1);
                t0 = std::chrono::steady_clock::now();
            }
        }
        seen = g;
        parked = park_.load(std::memory_order_relaxed);   // a park() from now on ends this job's spin
        if (stop_.load()) return;
        int nth = (int)(g & 15);
        if (id < nth) { (*job_)(id, nth); done_.fetch_add(1, std::memory_order_release); }
    }
}

void ThreadPool::run(int nth, const std::function<void(int, int)> &fn) {
    if (nth > n_) nth = n_;
    if (nth <= 1) { fn(0, 1); return; }
    job_ = &fn;
    done_.store(0, std::memory_order_relaxed);
    uint32_t cur = gen_.load(std::memory_order_relaxed);
    gen_.store((((cur >> 4) + 1) << 4) | (uint32_t)nth, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) futex_wake(&gen_);
    fn(0, nth);
    while (done_.load(std::memory_order_acquire) < nth - 1) __asm__ volatile("yield");
}

}  // namespace common
