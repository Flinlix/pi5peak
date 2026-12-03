#include <chrono>
#include <cstdio>
#include <vector>
#include "g4/model.h"
#include "../../src/mtp.h"
#include "../../src/threadpool.h"
#include "../../src/weightfile.h"
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    g4::ThreadPool pool(4); g4::ModelOptions mo; g4::Model m(argv[1], pool, mo);
    g4::Drafter d(*m.weight_file(), m);
    std::vector<float> h(1536, 0.5f), h2(1536);
    for (int nth : {1, 2, 3, 4}) { d.set_threads(&pool, nth); printf("threads %d\n", nth);
    for (int pos : {100, 600, 1500, 3000}) {
        double best = 1e9;
        for (int r = 0; r < 20; r++) { double a = ms(); d.step(1000, h.data(), pos, h2.data()); best = std::min(best, ms() - a); }
        printf("pos %d: draft step %.2f ms\n", pos, best);
    } }
}
