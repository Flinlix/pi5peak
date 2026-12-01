#include "threadpool.h"

#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <stdexcept>
#include <string>

namespace g4 {

static void futex_wait(std::atomic<uint32_t> *a, uint32_t val) {
    syscall(SYS_futex, (uint32_t *)a, FUTEX_WAIT_PRIVATE, val, nullptr, nullptr, 0);
}
static void futex_wake_all(std::atomic<uint32_t> *a) {
    syscall(SYS_futex, (uint32_t *)a, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
}
static inline void cpu_relax() { asm volatile("yield" ::: "memory"); }

static void pin(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu % std::thread::hardware_concurrency(), &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

ThreadPool::ThreadPool(int n, int first_cpu) : first_cpu_(first_cpu), n_(n) {
    // gen_ holds the job's thread count in 4 bits (see worker()): 16 would carry into the job
    // counter, no worker would take part and run() would wait forever
    if (n < 1 || n > 15) throw std::runtime_error("thread pool: 1..15 threads, not " + std::to_string(n));
    try {
        for (int i = 1; i < n; i++) threads_.emplace_back([this, i] { worker(i); });
    } catch (...) {   // one could not start: no destructor runs, and a thread not joined would end the process
        end();
        throw;
    }
}

ThreadPool::~ThreadPool() { end(); }

void ThreadPool::end() {
    stop_.store(true);
    gen_.store(((gen_.load() >> 4) + 1) << 4);
    for (int i = 1; i < n_; i++) { wake_[i].v.fetch_add(1); futex_wake_all(&wake_[i].v); }
    for (auto &t : threads_) t.join();
}

// gen_ packs (job counter << 4) | nth, so that a worker learns from one atomic value both that
// a new job exists and whether it takes part: a worker that does not take part never reads
// job_ / job_n_, which the next run() may already be rewriting.
// A sleeping worker is woken only for a job it takes part in (run() wakes the sleepers among
// 1..nth-1): the order is seq_cst on both sides (the worker sets its sleeping_ bit, then reads
// gen_; run() writes gen_, then reads sleeping_), so either the worker sees the job or run()
// sees the bit, and a wake between the worker's read of wake_[id] and its futex_wait makes that
// wait return at once.
void ThreadPool::worker(int id) {
    pin(first_cpu_ + id);
    uint32_t seen = 0, parked = 0;
    auto last = std::chrono::steady_clock::now();   // the end of the last job it took part in
    for (;;) {
        int spins = 0;
        uint32_t g;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            cpu_relax();
            if (++spins == 1024) {
                spins = 0;
                // park() since the last job began, or 2 ms after the last job it took part in
                if (park_.load(std::memory_order_relaxed) != parked || std::chrono::steady_clock::now() - last > std::chrono::milliseconds(2)) {
                    const uint32_t w = wake_[id].v.load();
                    sleeping_.fetch_or(1u << id);
                    if (gen_.load() == seen) futex_wait(&wake_[id].v, w);
                    sleeping_.fetch_and(~(1u << id));
                }
            }
        }
        seen = g;
        parked = park_.load(std::memory_order_relaxed);   // a park() from now on ends this job's spin
        if (stop_.load()) return;
        const int n = (int)(g & 15);
        if (id < n) {
            (*job_)(id, n);
            done_.fetch_add(1, std::memory_order_acq_rel);
            last = std::chrono::steady_clock::now();
        }
    }
}

void ThreadPool::run(int nth, const std::function<void(int, int)> &fn) {
    thread_local bool pinned = false;
    if (!pinned) { pin(first_cpu_); pinned = true; }
    if (nth > n_) nth = n_;
    if (nth <= 1) { job_n_ = 1; fn(0, 1); return; }
    job_ = &fn;
    job_n_ = nth;
    done_.store(0, std::memory_order_relaxed);
    bar_count_.store(0, std::memory_order_relaxed);
    const uint32_t cur = gen_.load(std::memory_order_relaxed);
    gen_.store((((cur >> 4) + 1) << 4) | (uint32_t)nth);  // seq_cst: must not reorder with the sleeping_ load below
    for (uint32_t m = sleeping_.load() & ((1u << nth) - 2); m; m &= m - 1) {
        const int i = __builtin_ctz(m);
        wake_[i].v.fetch_add(1);
        futex_wake_all(&wake_[i].v);
    }
    fn(0, nth);
    while (done_.load(std::memory_order_acquire) != nth - 1) cpu_relax();
}

void ThreadPool::barrier() {
    int n = job_n_;
    if (n <= 1) return;
    uint32_t g = bar_gen_.load(std::memory_order_acquire);
    if (bar_count_.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
        bar_count_.store(0, std::memory_order_relaxed);
        bar_gen_.fetch_add(1, std::memory_order_acq_rel);
    } else {
        while (bar_gen_.load(std::memory_order_acquire) == g) cpu_relax();
    }
}

}  // namespace g4
