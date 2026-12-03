// Perplexity with the exact full LM head: windows of W tokens (BOS + text), every position
// after the first scored, rows evaluated 8 at a time through all layers.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../../src/gguf.h"
#include "g4/model.h"
#include "../../src/threadpool.h"
#include "../../src/tokenizer.h"
#include "../../src/weightfile.h"
int main(int argc, char **argv) {
    const char *path = argv[1], *text_path = argv[2]; int W = argc > 3 ? atoi(argv[3]) : 512, maxw = argc > 4 ? atoi(argv[4]) : 4;
    g4::ThreadPool pool(4);
    g4::ModelOptions mo; mo.exact_head = true; mo.ctx = W + 16;
    g4::Model m(path, pool, mo);
    std::unique_ptr<g4::Tokenizer> tk;
    std::unique_ptr<g4::Gguf> g;
    if (m.weight_file()) tk = std::make_unique<g4::Tokenizer>(*m.weight_file());
    else { g = std::make_unique<g4::Gguf>(path); tk = std::make_unique<g4::Tokenizer>(*g); }
    std::ifstream f(text_path); std::stringstream ss; ss << f.rdbuf();
    auto toks = tk->encode(ss.str());
    fprintf(stderr, "%zu tokens\n", toks.size());
    double nll = 0; long n = 0;
    g4::Candidates c[8];
    std::vector<float> lp(8);
    for (int w = 0; w < maxw && (size_t)(w + 1) * (W - 1) <= toks.size(); w++) {
        std::vector<int32_t> win = {2};
        win.insert(win.end(), toks.begin() + (size_t)w * (W - 1), toks.begin() + (size_t)(w + 1) * (W - 1));
        int pos = 0;
        for (int i = 0; i + 1 < (int)win.size(); i += 8) {
            int k = std::min(8, (int)win.size() - 1 - i);
            std::vector<int32_t> tgt(win.begin() + i + 1, win.begin() + i + 1 + k);
            m.options().ppl_targets = tgt.data(); m.options().ppl_logprobs = lp.data();
            m.forward(win.data() + i, k, pos, k, c, 4);
            pos += k;
            for (int r = 0; r < k; r++) { nll -= lp[r]; n++; }
        }
        fprintf(stderr, "window %d: ppl so far %.4f (%ld tokens)\n", w, exp(nll / n), n);
    }
    printf("PPL %.4f over %ld tokens\n", exp(nll / n), n);
}
