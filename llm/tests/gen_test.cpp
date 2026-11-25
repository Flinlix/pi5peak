// Our engine: tokenize a chat prompt, print top-10 of the last position and a greedy continuation, with timings.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "../src/gguf.h"
#include "../src/model.h"
#include "../src/threadpool.h"
#include "../src/tokenizer.h"
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    const char *path = argv[1]; int ngen = atoi(argv[2]); std::string q = argv[3];
    int nth_dec = argc > 4 ? atoi(argv[4]) : 2; bool exact = argc > 5 && atoi(argv[5]);
    double t0 = ms();
    g4::ThreadPool pool(4);
    g4::ModelOptions mo; mo.exact_head = exact;
    g4::Model model(path, pool, mo);
    g4::Gguf g(path); g4::Tokenizer tk(g);
    double t1 = ms();
    fprintf(stderr, "load %.0f ms\n", t1 - t0);
    std::vector<int32_t> toks = {2, 105, 2364, 107};
    auto qt = tk.encode(q); toks.insert(toks.end(), qt.begin(), qt.end());
    for (int x : {106, 107, 105, 4368, 107}) toks.push_back(x);
    printf("ids:"); for (int t : toks) printf(" %d", t); printf("\n");
    g4::Candidates c;
    double a = ms();
    model.forward(toks.data(), toks.size(), 0, 1, &c, 4);
    double b = ms();
    printf("top:"); for (int i = 0; i < 10 && i < (int)c.top.size(); i++) printf(" %d:%.3f", c.top[i].second, c.top[i].first); printf("\n");
    fprintf(stderr, "prefill %zu tok: %.1f ms\n", toks.size(), b - a);
    int pos = toks.size(); std::string text; double tg0 = ms(); int n = 0;
    for (int s = 0; s <= ngen; s++) {
        int32_t t = c.top[0].second;
        printf("%d ", t); fflush(stdout);
        if (t == 106 || t == 1) break;
        text += tk.piece(t);
        model.forward(&t, 1, pos++, 1, &c, nth_dec); n++;
    }
    double tg1 = ms();
    printf("\n%s\n", text.c_str());
    fprintf(stderr, "decode %d tok: %.1f ms/tok\n", n, (tg1 - tg0) / std::max(n, 1));
}
