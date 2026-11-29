// The wake word's matching (decision 0034): whole words, capitals, accents and punctuation.
#include <cstdio>
#include <stdexcept>
#include "../src/wake.h"

int main() {
    struct Case { const char *list, *text; bool want; };
    const Case cases[] = {
        {"Jette", "Jette, wie spät ist es?", true},
        {"jette", "Wie spät ist es, JETTE?", true},
        {"Jette", "Wie spät ist es?", false},
        {"Jette", "Jettes Auto ist rot.", false},            // whole words only
        {"Jette", "Das ist Majette.", false},
        {"Jette", "", false},
        {"Jette, Yette", "Hallo Yette!", true},              // alternatives
        {"Jette,,", "Hallo Jette", true},
        {"hey Pi", "Hey, Pi! Was geht?", true},              // punctuation between the words
        {"hey pi", "Hey du, Pi", false},                     // in a row
        {"hey pi", "Hey Pippi", false},
        {"Älex", "Hallo älex.", true},                       // capitals with accents
        {"émile", "Bonjour Émile !", true},
        {"Œuvre", "Une œuvre.", true},
        {"Íñigo", "¿Íñigo?", true},
        {"João", "«JOÃO»", true},
        {"Jette", "„Jette“ – ja…", true},                    // typographic quotes and dashes
        {"Straße", "Die Straße", true},
        {"R2", "Hallo R2, los", true},
        {"Jette", "Jette\xC3", false},                       // a cut UTF-8 sequence is part of the word
        {"", "Jette", false},                                // off: no words
    };
    int bad = 0;
    for (const Case &c : cases) {
        const bool got = vp::has_wake_word(c.text, vp::parse_wake_words(c.list));
        if (got != c.want) { printf("FAIL: \"%s\" in \"%s\": %d\n", c.list, c.text, got); bad++; }
    }
    if (!vp::parse_wake_words("  ").empty()) { printf("FAIL: blank is not off\n"); bad++; }
    for (const char *l : {",", " ?! ", "«»"}) {
        try { vp::parse_wake_words(l); printf("FAIL: \"%s\" accepted\n", l); bad++; } catch (const std::runtime_error &) {}
    }
    printf(bad ? "FAIL wake words\n" : "PASS wake words\n");
    return bad != 0;
}
