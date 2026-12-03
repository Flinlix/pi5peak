// Probe for a provably exact LM-head screen (decision 0018). The 2-bit screen (0005) ranks the
// 262144 rows and the best 128 are rescored in Q8; the greedy token is the best rescored one.
// That is exact only if no row outside the 128 has a higher Q8 score. A row's Q8 score differs
// from its screen score by (w - w2) . x, with x the quantized activation the two share, so
//     |q8(r) - screen(r)| <= sum_b |x_b| |w_rb - w2_rb|  <=  |x| |w_r - w2_r|
// (Cauchy-Schwarz per 32-block, and over the whole row). Every row whose screen score plus its
// bound reaches the best rescored score could be the true best and would have to be rescored.
// This counts those rows for real final hidden states, with the row bound and the block bound,
// for the top 1 (greedy) and the top 64 (the exact set to sample from).
//
// usage: screen_bound_probe model.g4w states.f32 [max_states]
// (states.f32: final hidden states, 1536 floats each, from a research build with G4_DUMP_H)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include "../src/kernels.h"
#include "../src/weightfile.h"
using namespace g4;

constexpr int V = 262144, K = 1536, NB = K / 32;

static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float)m, -24) : std::ldexp((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}

template <class F> static void par(int n, F f) {
    const int T = 4;
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back([&, t] { for (int i = (int)((long)n * t / T); i < (int)((long)n * (t + 1) / T); i++) f(i); });
    for (auto &x : th) x.join();
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: screen_bound_probe model.g4w states.f32 [max_states]\n"); return 2; }
    WeightFile wf(argv[1]);
    const Blob &te = wf.get("tok_embd"), &s2 = wf.get("lm_screen2");
    Q8Mat q8{V, K, te.data};
    Q2Mat q2; q2.N = V; q2.K = K; q2.data = const_cast<uint8_t *>(s2.data);
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 2; }
    std::vector<float> H;
    { std::vector<float> buf(K); while (fread(buf.data(), 4, K, f) == (size_t)K) H.insert(H.end(), buf.begin(), buf.end()); fclose(f); }
    int n = (int)(H.size() / K);
    if (argc > 3) n = std::min(n, atoi(argv[3]));

    // per row and block: |w - w2| over the block (fp32), and the row's |w|, |w2|
    std::vector<float> dblk((size_t)V * NB), dn(V), wn(V);
    par(V, [&](int r) {
        const uint8_t *row = q8.data + q8.row_bytes() * r;
        const uint8_t *grp = q2.data + q2.group_bytes() * (r / 4);
        const int rr = r % 4;
        double tot = 0, wt = 0;
        for (int b = 0; b < NB; b++) {
            uint16_t hd; memcpy(&hd, row + b * 34, 2);
            const float dw = h2f(hd);
            const int8_t *qw = (const int8_t *)(row + b * 34 + 2);
            const uint8_t *blk = grp + b * 40;
            uint16_t hs; memcpy(&hs, blk + 2 * rr, 2);
            const float ds = h2f(hs);
            double e = 0;
            for (int j = 0; j < 32; j++) {
                const int c = j / 4, i = j % 4, vv = c / 4, fl = c % 4;
                const int q = (blk[8 + vv * 16 + 4 * rr + i] >> (2 * fl)) & 3;
                const double w = (double)dw * qw[j], w2 = (double)ds * (2 * q - 3);
                e += (w - w2) * (w - w2);
                wt += std::max(w * w, w2 * w2);
            }
            dblk[(size_t)r * NB + b] = (float)std::sqrt(e) * 1.000001f;   // rounded up
            tot += e;
        }
        dn[r] = (float)std::sqrt(tot) * 1.000001f;
        wn[r] = (float)std::sqrt(wt);
    });
    float wmax = 0; for (float x : wn) wmax = std::max(wmax, x);

    std::vector<int8_t> aq(K); std::vector<float> ad(NB), ad8(NB), ad2(NB), ac3(NB); std::vector<int32_t> asum(NB);
    ActQ a{aq.data(), ad.data(), ad8.data(), asum.data(), ad2.data(), ac3.data()};
    std::vector<float> ex(V), sc(V);
    // results per state
    std::vector<long> row1, blk1, row64, blk64;
    int screen_ok = 0;
    double margin_max = 0;
    for (int s = 0; s < n; s++) {
        quantize_act(H.data() + (size_t)s * K, K, a);
        par(V / 4, [&](int g) { gemm_q2(q2, &a, 1, sc.data(), V, g, g + 1); });
        par(V, [&](int r) { ex[r] = dot_q8_row(q8.data + q8.row_bytes() * r, a, K); });
        float xb[NB]; double xn2 = 0;
        for (int b = 0; b < NB; b++) {
            double e = 0;
            for (int j = 0; j < 32; j++) { const double x = (double)ad8[b] * aq[b * 32 + j]; e += x * x; }
            xb[b] = (float)std::sqrt(e) * 1.000001f; xn2 += e;
        }
        const float xn = (float)std::sqrt(xn2) * 1.000001f;
        if (s == 0) {
            // the decoding above against the kernels: the screen and Q8 scores of 4096 rows in double
            double dev2 = 0, dev8 = 0;
            for (int r = 0; r < 4096; r++) {
                const uint8_t *row = q8.data + q8.row_bytes() * r, *grp = q2.data + q2.group_bytes() * (r / 4);
                double y2 = 0, y8 = 0;
                for (int b = 0; b < NB; b++) {
                    uint16_t hd, hs; memcpy(&hd, row + b * 34, 2); memcpy(&hs, grp + b * 40 + 2 * (r % 4), 2);
                    for (int j = 0; j < 32; j++) {
                        const int c = j / 4, q = (grp[b * 40 + 8 + c / 4 * 16 + 4 * (r % 4) + j % 4] >> (2 * (c % 4))) & 3;
                        const double x = (double)ad8[b] * aq[b * 32 + j];
                        y2 += h2f(hs) * (2.0 * q - 3) * x;
                        y8 += h2f(hd) * (double)((const int8_t *)(row + b * 34 + 2))[j] * x;
                    }
                }
                dev2 = std::max(dev2, std::fabs(y2 - sc[r])); dev8 = std::max(dev8, std::fabs(y8 - ex[r]));
            }
            printf("decoding check, 4096 rows: screen within %.2g, Q8 within %.2g of the kernels\n", dev2, dev8);
        }
        // float evaluation of both scores: 48 block terms, each |term| <= |x_b| |w_b|; the sum's
        // rounding is below 2 * 50 u * |x| |w| (u = 2^-24), for the screen and the Q8 score each
        const double margin = 4.0 * 50 * std::ldexp(1.0, -24) * xn * wmax;
        margin_max = std::max(margin_max, margin);
        // the engine: the screen's best 128, rescored; the best rescored and the 64th best
        std::vector<int> idx(V); for (int r = 0; r < V; r++) idx[r] = r;
        std::partial_sort(idx.begin(), idx.begin() + 128, idx.end(), [&](int x, int y) { return sc[x] > sc[y] || (sc[x] == sc[y] && x < y); });
        std::vector<float> resc; for (int i = 0; i < 128; i++) resc.push_back(ex[idx[i]]);
        std::sort(resc.rbegin(), resc.rend());
        const float best = resc[0], kth = resc[63];
        float true_best = -INFINITY; for (int r = 0; r < V; r++) true_best = std::max(true_best, ex[r]);
        screen_ok += true_best == best;
        long c_r1 = 0, c_b1 = 0, c_r64 = 0, c_b64 = 0;
        for (int r = 0; r < V; r++) {
            float bb = 0; for (int b = 0; b < NB; b++) bb += xb[b] * dblk[(size_t)r * NB + b];
            const double ur = (double)sc[r] + (double)xn * dn[r] + margin, ub = (double)sc[r] + bb * 1.0001 + margin;
            c_r1 += ur >= best; c_b1 += ub >= best; c_r64 += ur >= kth; c_b64 += ub >= kth;
        }
        row1.push_back(c_r1); blk1.push_back(c_b1); row64.push_back(c_r64); blk64.push_back(c_b64);
        if (s % 100 == 0) fprintf(stderr, "state %d/%d: rows to rescore, greedy: %ld (row bound) %ld (block bound)\n", s, n, c_r1, c_b1);
    }
    auto stat = [&](const char *name, std::vector<long> v) {
        std::sort(v.begin(), v.end());
        double mean = 0; for (long x : v) mean += x; mean /= v.size();
        int le128 = 0; for (long x : v) le128 += x <= 128;
        printf("%-28s median %7ld  mean %9.0f  p90 %7ld  max %7ld  (<= 128: %d of %zu)\n", name, v[v.size() / 2], mean, v[v.size() * 9 / 10], v.back(), le128, v.size());
    };
    printf("states %d; the screen's best 128 held the exact best in %d; float margin <= %.2g\n", n, screen_ok, margin_max);
    printf("rows whose bound reaches the best rescored score (of %d):\n", V);
    stat("greedy, row bound", row1);
    stat("greedy, block bound", blk1);
    stat("top 64, row bound", row64);
    stat("top 64, block bound", blk64);
    return 0;
}
