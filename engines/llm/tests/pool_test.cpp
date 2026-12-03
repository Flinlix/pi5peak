// The thread pool (decision 0016): jobs on every thread count in a mixed order, with pauses that
// put the workers to sleep, must each run on exactly their threads and come back; a worker left
// out of many jobs (asleep, not woken for them) must still be woken for the next job it is in;
// and the left-out worker must not use its core meanwhile. Exits 1 on a wrong count or a busy
// core; a hang is caught by make test's timeout.
#include <sys/resource.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include "../src/threadpool.h"

static double thread_cpu_ms() {
    struct rusage r; getrusage(RUSAGE_SELF, &r);
    return (r.ru_utime.tv_sec + r.ru_stime.tv_sec) * 1e3 + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1e3;
}

int main() {
    int fails = 0;
    {
        g4::ThreadPool p(4);
        std::atomic<long> sum{0};
        long want = 0;
        unsigned x = 12345;
        for (int i = 0; i < 200000; i++) {
            x = x * 1103515245u + 12345u;
            const int n = 1 + (int)((x >> 16) % 4);
            p.run(n, [&](int tid, int nth) { if (nth == n && tid < n) sum.fetch_add(1); });
            want += n;
            if (i % 20000 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));   // all asleep
        }
        printf("200000 jobs on 1 to 4 threads: %ld thread runs (expect %ld)\n", sum.load(), want);
        fails += sum.load() != want;
    }
    {
        // 3 of 4 threads for 1 s: the fourth worker sleeps; the process's CPU time is that of 3
        g4::ThreadPool p(4);
        p.run(4, [](int, int) {});
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const double c0 = thread_cpu_ms();
        const auto t0 = std::chrono::steady_clock::now();
        long jobs = 0;
        while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1)) {
            p.run(3, [](int, int) { volatile int k = 0; for (int i = 0; i < 20000; i++) k = k + i; });
            jobs++;
        }
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double cores = (thread_cpu_ms() - c0) / wall;
        std::atomic<int> four{0};
        p.run(4, [&](int, int) { four.fetch_add(1); });   // the sleeping worker is woken for this one
        printf("%ld jobs on 3 of 4 threads: %.2f cores busy (expect about 3), then a job on 4: %d threads\n", jobs, cores, four.load());
        fails += cores > 3.4 || four.load() != 4;
    }
    return fails ? 1 : 0;
}
