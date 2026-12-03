// Reference perplexity, same protocol as research/reference/ppl.cpp: windows of W tokens (BOS + text), all positions scored.
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
int main(int argc, char **argv) {
    int W = argc > 3 ? atoi(argv[3]) : 512, maxw = argc > 4 ? atoi(argv[4]) : 4;
    llama_backend_init(); llama_log_set([](ggml_log_level,const char*,void*){},nullptr);
    llama_model *m = llama_model_load_from_file(argv[1], llama_model_default_params());
    const llama_vocab *V = llama_model_get_vocab(m);
    std::ifstream f(argv[2]); std::stringstream ss; ss << f.rdbuf(); std::string text = ss.str();
    std::vector<llama_token> toks(text.size() + 16);
    int nt = llama_tokenize(V, text.c_str(), text.size(), toks.data(), toks.size(), false, false); toks.resize(nt);
    auto cp = llama_context_default_params(); cp.n_ctx = W + 16; cp.n_batch = W; cp.n_ubatch = W; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context *ctx = llama_init_from_model(m, cp);
    int nv = llama_vocab_n_tokens(V);
    double nll = 0; long n = 0;
    for (int w = 0; w < maxw && (size_t)(w + 1) * (W - 1) <= toks.size(); w++) {
        llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        std::vector<llama_token> win = {2};
        win.insert(win.end(), toks.begin() + (size_t)w * (W - 1), toks.begin() + (size_t)(w + 1) * (W - 1));
        llama_batch b = llama_batch_init(win.size(), 0, 1);
        for (size_t i = 0; i < win.size(); i++) { b.token[i] = win[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        b.n_tokens = win.size();
        llama_decode(ctx, b);
        for (size_t i = 0; i + 1 < win.size(); i++) {
            const float *l = llama_get_logits_ith(ctx, i);
            double mx = *std::max_element(l, l + nv), s = 0;
            for (int v = 0; v < nv; v++) s += exp(l[v] - mx);
            nll -= l[win[i + 1]] - mx - log(s); n++;
        }
        llama_batch_free(b);
    }
    printf("PPL %.4f over %ld tokens\n", exp(nll / n), n);
}
