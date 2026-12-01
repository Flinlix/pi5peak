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
        {"az09", "Ja, AZ09!", true},                         // the first and last letters and digits are part of words
        {"a", "Aa z", false},
        {"z", "Zz 9", false},
        {"0", "10", false},
        {"9", "99", false},
        {"drei", "zwei\u00D7drei", true},                    // the signs for times and divided by separate words
        {"drei", "sechs\u00F7drei", true},
        {"\u00E0 la", "\u00C0 la", true},                    // the first and last capitals with a lower case in Latin-1
        {"\u00FEor", "\u00DEor", true},
        {"\u00DFa", "\u00FFa", false},                       // these two are lower case already, 0x20 apart
        {"ana", "\u0161ana", false},                         // a letter beyond Latin-1 is part of the word
        {"ja", "ja\u20AC", false},                           // so is a sign that is no quote or dash
        {"ja", "ja\u00A0nein", true},                        // a no-break space is not
        {"ja", "ja\u2026", true},                            // and an ellipsis at the end of the text is not
        {"ja nein", "ja\u2014nein", true},
        {"x,y", "nur y", true},                              // alternatives of one letter, the last one too
        {"x,y", "xy", false},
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
