// Reference: feed token ids (args), print top-10 logits of last position and a greedy continuation.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
int main(int argc, char **argv) {
    llama_backend_init(); llama_log_set([](ggml_log_level,const char*,void*){},nullptr);
    llama_model *m = llama_model_load_from_file(argv[1], llama_model_default_params());
    const llama_vocab *V = llama_model_get_vocab(m);
    int ngen = atoi(argv[2]);
    std::vector<llama_token> toks; for (int i = 3; i < argc; i++) toks.push_back(atoi(argv[i]));
    auto cp = llama_context_default_params(); cp.n_ctx = 2048; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context *ctx = llama_init_from_model(m, cp);
    llama_batch b = llama_batch_get_one(toks.data(), toks.size());
    llama_decode(ctx, b);
    int nv = llama_vocab_n_tokens(V);
    for (int step = 0; step <= ngen; step++) {
        const float *l = llama_get_logits_ith(ctx, -1);
        std::vector<int> idx(nv); for (int i = 0; i < nv; i++) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int c) { return l[a] > l[c]; });
        if (step == 0) { printf("top:"); for (int i = 0; i < 10; i++) printf(" %d:%.3f", idx[i], l[idx[i]]); printf("\n"); }
        llama_token t = idx[0];
        printf("%d ", t); fflush(stdout);
        if (t == 106 || t == 1) break;
        llama_batch b1 = llama_batch_get_one(&t, 1); llama_decode(ctx, b1);
    }
    printf("\n");
}
