// Thread pools made and destroyed in quick succession, with and without a job at once: a worker
// that starts after the destructor (or the first run) changed the generation must not hang.
// Exits 1 on a wrong count; a hang is caught by make test's timeout.
#include <atomic>
#include <cstdio>
#include "common/threadpool.h"
int main() {
    std::atomic<int> sum{0};
    for (int i = 0; i < 5000; i++) {
        common::ThreadPool p(4);
        if (i % 2) p.run(4, [&](int, int) { sum.fetch_add(1); });
    }
    printf("5000 pools, %d job parts run (expect 10000)\n", sum.load());
    return sum.load() == 10000 ? 0 : 1;
}
