// Prints the token ids of each line of a file (one line per input line), for comparison with llama.cpp.
#include <cstdio>
#include <fstream>
#include <string>
#include "../src/gguf.h"
#include "../src/tokenizer.h"
int main(int argc, char **argv) {
    g4::Gguf g(argv[1]); g4::Tokenizer tk(g);
    std::ifstream f(argv[2]); std::string line;
    while (std::getline(f, line)) {
        // allow \n escapes in the corpus
        std::string s; for (size_t i = 0; i < line.size(); i++) { if (line[i]=='\\' && i+1<line.size() && line[i+1]=='n') { s+='\n'; i++; } else s+=line[i]; }
        auto ids = tk.encode(s);
        for (size_t i = 0; i < ids.size(); i++) printf("%s%d", i ? " " : "", ids[i]);
        printf("\n");
    }
}
