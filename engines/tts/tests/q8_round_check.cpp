// Q8Act::quantize rounds with vector instructions (decision 0009); it must give the int8 values
// and scales of the scalar code it replaced, (int8_t)std::lround(x * id) per value, bit for bit.
// 1. Every one of the 2^32 float bit patterns (NaN, infinities, denormals, ties, values out of
//    int8 and int32 range) through q8_round with id = 1 (x * 1 is x) against (int8_t)lround(x).
// 2. Random rows (normal values at scales from 1e-42 to 1e30, exact ties k + 0.5, zero blocks,
//    one large value per block) through Q8Act::quantize against the scalar code.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "p40/kernels.h"
using namespace p40;

static void scalar_quantize(const float *x, int m, int k, std::vector<int8_t> &q, std::vector<float> &d) {
    q.resize((size_t)m * k); d.resize((size_t)m * (k / 32));
    for (int r = 0; r < m; r++)
        for (int b = 0; b < k / 32; b++) {
            const float *s = x + (size_t)r * k + b * 32;
            float amax = 0;
            for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(s[i]));
            float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
            for (int i = 0; i < 32; i++) q[(size_t)r * k + b * 32 + i] = (int8_t)std::lround(s[i] * id);
            d[(size_t)r * (k / 32) + b] = (float)(_Float16)dd;
        }
}

int main() {
    // 1. exhaustive
    const int nth = 4;
    std::vector<unsigned long long> bad(nth, 0);
    std::vector<std::thread> th;
    for (int t = 0; t < nth; t++)
        th.emplace_back([t, &bad] {
            constexpr int B = 4096;
            std::vector<float> x(B);
            std::vector<int8_t> q(B);
            const uint64_t lo = (1ull << 32) / nth * t, hi = (1ull << 32) / nth * (t + 1);
            for (uint64_t u = lo; u < hi; u += B) {
                for (int i = 0; i < B; i++) { uint32_t v = (uint32_t)(u + i); memcpy(&x[i], &v, 4); }
                q8_round(x.data(), 1.f, q.data(), B);
                for (int i = 0; i < B; i++)
                    if (q[i] != (int8_t)std::lround(x[i])) {
                        if (bad[t]++ < 5) { uint32_t v; memcpy(&v, &x[i], 4); fprintf(stderr, "differs at 0x%08x: %d vs %d\n", v, q[i], (int8_t)std::lround(x[i])); }
                    }
            }
        });
    for (auto &x : th) x.join();
    unsigned long long nbad = 0;
    for (auto b : bad) nbad += b;
    printf("all 2^32 floats: %llu differ\n", nbad);
    // 2. random rows
    std::mt19937_64 rng(5);
    std::normal_distribution<float> nd;
    std::uniform_real_distribution<float> ue(-42, 30);
    unsigned long long rows = 0, rbad = 0;
    for (int it = 0; it < 20000; it++) {
        const int m = 1 + (int)(rng() % 4), k = 512 * (1 + (int)(rng() % 4));
        std::vector<float> x((size_t)m * k);
        for (int b = 0; b < m * k / 32; b++) {
            const int kind = (int)(rng() % 6);
            const float sc = std::pow(10.f, ue(rng));
            for (int i = 0; i < 32; i++) {
                float &v = x[(size_t)b * 32 + i];
                switch (kind) {
                    case 0: v = 0; break;                                                  // a zero block
                    case 1: v = i == 0 ? 127.f : (float)((int)(rng() % 254) - 127) + 0.5f; break;      // id 1: ties
                    case 2: v = i == 0 ? -254.f : (float)(2 * ((int)(rng() % 254) - 127) + 1); break;  // id 0.5: ties
                    case 3: v = i == 7 ? sc * 1e3f : nd(rng) * sc; break;                  // one large value
                    default: v = nd(rng) * sc; break;
                }
            }
        }
        Q8Act a;
        a.quantize(x.data(), m, k);
        std::vector<int8_t> q;
        std::vector<float> d;
        scalar_quantize(x.data(), m, k, q, d);
        rows += m;
        rbad += memcmp(q.data(), a.q.data(), q.size()) != 0 || memcmp(d.data(), a.d.data(), d.size() * 4) != 0;
    }
    printf("%llu random rows: %llu calls differ\n", rows, rbad);
    return nbad || rbad ? 1 : 0;
}
