// Golden test of the sentence splitter: each text is fed in 3-byte pieces (as tokens arrive), with
// sentences only and with the first-clause option; `make test` compares the output with
// tests/split_expected.txt. Terminators and closing quotes that arrive after a sentence was
// handed to TTS are dropped from it (the sentence is not held back for them), as the expected
// output shows for "Wirklich?!" and "»Ja.«"; take_late() hands them out for the heard text ("late").
#include <cstdio>
#include "../src/sentences.h"
int main() {
    const char *tests[] = {"Der Mond ist am 15. Mai voll. Dann", "Das kostet ca. 3,5 Euro, mehr nicht. Ok", "Hallo, ich bin dein Assistent und helfe dir gern. Ja", "Wirklich?! Ja.", "Das ist z.B. so... und so.", "Er sagte: \xC2\xBBJa.\xC2\xAB Dann ging er.", "Das heißt d.h. etwas. Gut", "Es ist 14:32 Uhr und spät genug – wirklich, ja.", "Wie bitte?! Nein.",
                           "Mr. Smith arrived at 5 p.m. today. Then", "Bonjour ! M. Dupont, c'est-\xC3\xA0-dire p.ex. lui. Oui",
                           "\xC2\xBFQu\xC3\xA9 tal? La Sra. Garc\xC3\xAD" "a vino. Bien", "Ol\xC3\xA1! O Sr. Silva chegou. Sim"};
    for (const char *t : tests) for (int cw : {0, 4}) {
        vp::SentenceSplitter s; s.first_clause_words = cw;
        printf("[%d] %s ->", cw, t);
        std::string str(t), late;
        for (size_t i = 0; i < str.size(); i += 3) {
            for (auto &x : s.add(str.substr(i, 3))) printf(" |%s|", x.c_str());
            late += s.take_late();
        }
        printf(" rest |%s|", s.flush().c_str());
        if (!late.empty()) printf(" late |%s|", late.c_str());
        printf("\n");
    }
}
