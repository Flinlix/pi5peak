// Another program on the Pi, for the pipeline to run beside (decision 0033): MEM threads stream
// 128 MB each (memory bandwidth, as a decode or a video does) and CPU threads compute in their
// registers (no memory traffic), none of them pinned, for SECONDS seconds (0: until killed).
//   build/loadgen MEM CPU SECONDS
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static std::atomic<bool> g_stop{false};

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: loadgen MEM CPU SECONDS\n"); return 2; }
    const int mem = atoi(argv[1]), cpu = atoi(argv[2]);
    const double secs = atof(argv[3]);
    std::signal(SIGTERM, [](int) { g_stop = true; });
    std::signal(SIGINT, [](int) { g_stop = true; });
    std::atomic<double> gb{0};
    std::vector<std::thread> th;
    for (int t = 0; t < mem; t++)
        th.emplace_back([&gb] {
            const size_t n = 32u << 20;   // floats: 128 MB
            std::vector<float> v(n, 1.f);
            float32x4_t s = vdupq_n_f32(0);
            double done = 0;
            while (!g_stop.load(std::memory_order_relaxed)) {
                for (size_t i = 0; i < n && !g_stop.load(std::memory_order_relaxed); i += 16)
                    s = vaddq_f32(s, vaddq_f32(vaddq_f32(vld1q_f32(&v[i]), vld1q_f32(&v[i + 4])), vaddq_f32(vld1q_f32(&v[i + 8]), vld1q_f32(&v[i + 12]))));
                done += n * 4 / 1e9;
            }
            double g = gb.load();
            while (!gb.compare_exchange_weak(g, g + done)) {}
            if (vaddvq_f32(s) == 42.f) printf("!");
        });
    for (int t = 0; t < cpu; t++)
        th.emplace_back([] {
            float32x4_t a = vdupq_n_f32(1.0001f), b = vdupq_n_f32(0.9999f), c = vdupq_n_f32(0);
            while (!g_stop.load(std::memory_order_relaxed))
                for (int i = 0; i < 1 << 20; i++) c = vfmaq_f32(c, a, b);
            if (vaddvq_f32(c) == 42.f) printf("!");
        });
    const auto t0 = std::chrono::steady_clock::now();
    while (!g_stop.load() && (secs <= 0 || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs))
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    g_stop = true;
    for (auto &t : th) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "loadgen: %d memory threads %.1f GB/s, %d compute threads, %.0f s\n", mem, gb.load() / s, cpu, s);
}
