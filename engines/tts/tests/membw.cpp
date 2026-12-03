// A decode-like memory load: 3 threads on cores 1-3 stream their own 200 MB (an LLM decode reads
// its weights once per token) for SECONDS seconds.
#include <pthread.h>
#include <sched.h>
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
int main(int argc, char **argv) {
    const double secs = argc > 1 ? atof(argv[1]) : 60;
    std::atomic<bool> stop{false};
    std::atomic<double> gb{0};
    std::vector<std::thread> th;
    for (int c = 1; c <= 3; c++)
        th.emplace_back([c, &stop, &gb] {
            cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c, &cs); pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
            const size_t n = 50u << 20;   // floats: 200 MB
            std::vector<float> v(n, 1.f);
            float32x4_t s = vdupq_n_f32(0);
            double done = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                for (size_t i = 0; i < n && !stop.load(std::memory_order_relaxed); i += 16)
                    s = vaddq_f32(s, vaddq_f32(vaddq_f32(vld1q_f32(&v[i]), vld1q_f32(&v[i + 4])), vaddq_f32(vld1q_f32(&v[i + 8]), vld1q_f32(&v[i + 12]))));
                done += n * 4 / 1e9;
            }
            double g = gb.load(); while (!gb.compare_exchange_weak(g, g + done)) {}
            if (vaddvq_f32(s) == 42.f) printf("!");
        });
    auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    stop = true;
    for (auto &t : th) t.join();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "membw: %.1f GB/s over %.0f s\n", gb.load() / s, s);
}
