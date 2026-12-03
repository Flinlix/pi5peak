// `norm_dump [lang]`: for each stdin line, print normalize_text(line, lang) as one line (lang de
// by default; compare with `reftool chunks <tokenizer.json> <lang>`, field "normalized"). Lines
// are split as Rust's `lines()` splits them: at "\n", with one trailing "\r" dropped.
#include <cstdio>
#include <iostream>
#include <string>
#include "p40/normalize.h"
int main(int argc, char **argv) {
    p40::Lang lang = p40::Lang::De;
    if (argc > 2 || (argc == 2 && !p40::parse_lang(argv[1], lang))) {
        fprintf(stderr, "usage: norm_dump [de|en|fr|es|pt] < lines\n");
        return 2;
    }
    std::ios::sync_with_stdio(false);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::cout << p40::normalize_text(line, lang) << '\n';
    }
}
