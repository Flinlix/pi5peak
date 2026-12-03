// Golden test of the sentence splitter: each text is fed in 3-byte pieces (as tokens arrive), with
// sentences only and with the first-clause option; `make test` compares the output with
// tests/data/split_expected.txt. Terminators and closing quotes that arrive after a sentence was
// handed to TTS are dropped from it (the sentence is not held back for them), as the expected
// output shows for "Wirklich?!" and "»Ja.«"; take_late() hands them out for the heard text ("late").
// Then more texts (line ends, dashes, numbers, closing quotes, ...) in pieces of 1 byte, of 5 bytes
// and as a whole, since where a piece ends can change the result.
#include <cstdio>
#include <string>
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
    const char *more[] = {"Erste Zeile\nzweite Zeile\n\nDritte", "\n\n  Hallo.  Du", "...", "  ", "5. Mai. Gut. Ja", "A. Meier kommt. Ok", "Ich bin X. Gut",
                          "Wow!!! Echt??? Ja", "Er rief: \"(Halt!)\" Dann lief er.", "Na ja... Also gut. Ok", "Um 14:30 Uhr: los geht es jetzt. Ok",
                          "Das sind eins zwei 3,5 Kilo, danke. Ja", "Das Auto kostet 3, das Rad kostet 4. Ja", "Wir gehen heute - wenn es geht - ins Kino. Ja",
                          "Wir gehen - ja - heim; dann essen wir; und schlafen. Ok", "Rock-Musik ist gut, ich mag's sehr, ja. Ok", "\xC3\x9C" "ber uns, \xC3\xA4lter als wir alle, ja. Ok",
                          "Eins, zwei, drei, vier, f\xC3\xBCnf. Ok", "Er kam \xE2\x80\x93 sah \xE2\x80\x93 siegte \xE2\x80\x93 ging. Ok", "Kurz. Ein langer Satz, der weitergeht, kommt. Ok",
                          // a dotted abbreviation letter by letter, also as the first word; a letter as the last one
                          "Take e.g. this one. Ok", "e.g. this one. Ok", "Come at 5 a.m. or i.e. now. Ok", "Ich bin Y. ",
                          // no space after the end of a sentence or a clause
                          "Halt!Dann weiter. Ok", "Das ist gut.Dann weiter. Ok", "Wir haben heute hier,5 davon. Ok", "Das sind heute 4;5 oder mehr, ja. Ok",
                          // what could go on is the last there is
                          "Eins zwei drei vier - ", "Eins zwei drei vier \xE2\x80\x93 ", "Das kostet heute 3, ", "  Hallo \n Du ",
                          // the byte 0x80 is part of a word; a word of one letter is the first one
                          "\xC3\x80S vezes sim, vamos. Ok", "Er kam aus \xC3\x80z. Dann ging er. Ok", "A eins zwei drei, vier. Ok",
                          "3,5 Kilo reichen mir, ja. Ok"};
    for (const char *t : more) for (int cw : {0, 1, 4}) for (size_t size : {(size_t)1, (size_t)5, std::string(t).size()}) {
        vp::SentenceSplitter s; s.first_clause_words = cw;
        const std::string str(t);
        std::string line = "[" + std::to_string(cw) + "/" + (size == str.size() ? "all" : std::to_string(size)) + "] " + str + " ->", late;
        for (size_t i = 0; i < str.size(); i += size) {
            for (auto &x : s.add(str.substr(i, size))) line += " |" + x + "|";
            late += s.take_late();
        }
        line += " rest |" + s.flush() + "|" + (late.empty() ? "" : " late |" + late + "|");
        line += s.flush().empty() ? "" : " (not empty after flush)";
        for (char c : line) c == '\n' ? printf("\\n") : printf("%c", c);
        printf("\n");
    }
}
