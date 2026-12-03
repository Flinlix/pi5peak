// Greedy generation with and without MTP speculation: same output? acceptance, ms/token.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../src/gguf.h"
#include "../src/model.h"
#include "../src/mtp.h"
#include "../src/threadpool.h"
#include "../src/tokenizer.h"
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    const char *path = argv[1], *apath = argv[2]; int ngen = atoi(argv[3]); std::string q = argv[4];
    int td = argc > 5 ? atoi(argv[5]) : 2, tv = argc > 6 ? atoi(argv[6]) : 4;
    g4::ThreadPool pool(4); g4::ModelOptions mo; g4::Model model(path, pool, mo);
    double a0 = ms(); g4::Drafter dr(apath, model); fprintf(stderr, "drafter load %.0f ms\n", ms() - a0);
    g4::Gguf g(path); g4::Tokenizer tk(g);
    std::vector<int32_t> prompt = {2, 105, 2364, 107};
    auto qt = tk.encode(q); prompt.insert(prompt.end(), qt.begin(), qt.end());
    for (int x : {106, 107, 105, 4368, 107}) prompt.push_back(x);
    g4::Candidates c[8];
    // plain greedy
    std::vector<int32_t> ref;
    {
        model.forward(prompt.data(), prompt.size(), 0, 1, c, 4);
        int pos = prompt.size(); double t0 = ms();
        for (int s = 0; s < ngen; s++) { int32_t t = c[0].top[0].second; ref.push_back(t); if (t == 106) break; model.forward(&t, 1, pos++, 1, c, td); }
        fprintf(stderr, "plain: %zu tok, %.1f ms/tok\n", ref.size(), (ms() - t0) / ref.size());
    }
    for (int K : {1, 2, 3, 4, 5}) {
        model.forward(prompt.data(), prompt.size(), 0, 1, c, 4);
        int pos = prompt.size();
        std::vector<float> h(model.hidden(0), model.hidden(0) + 1536), h2(1536);
        std::vector<int32_t> out; int32_t t = c[0].top[0].second; out.push_back(t);
        int steps = 0, drafted = 0, accepted = 0; double tdraft = 0, tver = 0; double t0 = ms();
        while ((int)out.size() < ngen && t != 106) {
            std::vector<int32_t> toks = {t};
            double d0 = ms();
            std::vector<float> hh = h;
            for (int k = 0; k < K; k++) { int32_t d = dr.step(toks.back(), hh.data(), pos, h2.data()); hh = h2; toks.push_back(d); }
            double d1 = ms(); tdraft += d1 - d0;
            model.forward(toks.data(), toks.size(), pos, toks.size(), c, tv);
            tver += ms() - d1;
            int i = 0; while (i < K && c[i].top[0].second == toks[i + 1]) i++;
            steps++; drafted += K; accepted += i;
            for (int j = 1; j <= i; j++) out.push_back(toks[j]);
            pos += i + 1;
            memcpy(h.data(), model.hidden(i), 1536 * 4);
            t = c[i].top[0].second; out.push_back(t);
            bool end = false; for (int j = 1; j <= i; j++) if (toks[j] == 106) end = true;
            if (end) break;
        }
        double el = ms() - t0;
        int n = std::min(out.size(), ref.size()); int same = 0; while (same < n && out[same] == ref[same]) same++;
        fprintf(stderr, "K=%d: %zu tok, %.1f ms/tok, accept %.2f (%d/%d), %.1f tok/step, draft %.1f ms/step, verify %.1f ms/step, matches plain for %d/%zu\n",
                K, out.size(), el / out.size(), (double)accepted / drafted, accepted, drafted, (double)out.size() / steps, tdraft / steps, tver / steps, same, ref.size());
    }
    std::string s; for (int t : ref) s += tk.piece(t); printf("%s\n", s.c_str());
}
