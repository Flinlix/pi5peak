#include "llama.h"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
int main(int argc, char **argv) {
    llama_backend_init(); llama_log_set([](ggml_log_level,const char*,void*){},nullptr);
    auto mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model *m = llama_model_load_from_file(argv[1], mp); const llama_vocab *v = llama_model_get_vocab(m);
    std::ifstream f(argv[2]); std::string line;
    while (std::getline(f, line)) {
        std::string s; for (size_t i = 0; i < line.size(); i++) { if (line[i]=='\\' && i+1<line.size() && line[i+1]=='n') { s+='\n'; i++; } else s+=line[i]; }
        std::vector<llama_token> t(s.size() * 4 + 16);
        int n = llama_tokenize(v, s.c_str(), s.size(), t.data(), t.size(), false, false);
        for (int i = 0; i < n; i++) printf("%s%d", i ? " " : "", t[i]);
        printf("\n");
    }
}
