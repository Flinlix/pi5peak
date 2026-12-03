// For each stdin line, print its token ids as one JSON line (compare with reftool tok).
#include <iostream>
#include <string>
#include "tokenizer.h"
int main(int argc, char **argv) {
    p40::Tokenizer tok(argc > 1 ? argv[1] : "models/de/tokenizer.json");
    std::string line;
    while (std::getline(std::cin, line)) {
        auto ids = tok.encode(line);
        std::cout << "[";
        for (size_t i = 0; i < ids.size(); i++) std::cout << (i ? "," : "") << ids[i];
        std::cout << "]\n";
    }
}
