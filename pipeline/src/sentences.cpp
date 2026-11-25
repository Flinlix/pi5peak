#include "sentences.h"

#include <cctype>
#include <cstring>

namespace vp {

namespace {
std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
// lower-case words (without the final dot) after which a dot does not end a sentence, in the five
// languages of the voices, in one list. A word listed that ends a sentence only joins it to the
// next one (one longer chunk), while a split after an abbreviation is heard ("M." alone before
// "Dupont"), so a word is left out only when it often ends a sentence (English and Spanish "No.")
const char *kAbbrev[] = {
    // German
    "z.b", "d.h", "u.a", "bzw", "ca", "dr", "prof", "nr", "usw", "etc", "vgl", "evtl", "ggf", "inkl", "bspw",
    "jan", "feb", "mio", "mrd", "str", "tel", "z", "u",
    // English
    "mr", "mrs", "ms", "st", "e.g", "i.e", "vs", "jr", "sr", "approx", "dept", "a.m", "p.m",
    // French
    "m", "mme", "mlle", "p.ex", "cf", "env", "av", "bd",
    // Spanish
    "sra", "srta", "dra", "ud", "uds", "p.ej", "aprox", "p\xC3\xA1g", "n\xC3\xBAm",
    // Portuguese
    "exa", "sras", "srs", "pg"};
// closing quotes and brackets that stay with the sentence before them (whole UTF-8 sequences)
size_t skip_closers(const std::string &s, size_t e) {
    static const char *cl[] = {"\"", "'", ")", "\xC2\xBB", "\xC2\xAB", "\xE2\x80\x9C", "\xE2\x80\x9D", "\xE2\x80\x99", "\xE2\x80\x9A", "\xE2\x80\x9E"};
    for (bool more = true; more && e < s.size();) {
        more = false;
        for (const char *c : cl) if (s.compare(e, strlen(c), c) == 0) { e += strlen(c); more = true; break; }
    }
    return e;
}
bool abbreviation(const std::string &s, size_t dot) {
    // the dotted word around the dot ("d.h." for either of its dots), without its last dot
    auto wc = [&](size_t k) { return std::isalpha((unsigned char)s[k]) || s[k] == '.' || (unsigned char)s[k] >= 0x80; };
    size_t a = dot, b = dot + 1;
    while (a > 0 && wc(a - 1)) a--;
    while (b < s.size() && wc(b)) b++;
    std::string w = s.substr(a, b - a);
    while (!w.empty() && w.back() == '.') w.pop_back();
    for (auto &c : w) c = (char)std::tolower((unsigned char)c);
    for (const char *ab : kAbbrev) if (w == ab) return true;
    return false;
}
}  // namespace

size_t sentence_end(const std::string &s) {
    bool content = false;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        if (std::isalnum(c) || c >= 0x80) { content = true; continue; }
        if (!content) continue;
        if (c == '\n') return i + 1;
        if (c == '!' || c == '?') {
            size_t e = i + 1;
            while (e < s.size() && (s[e] == '!' || s[e] == '?')) e++;
            return skip_closers(s, e);
        }
        if (c == '.') {
            if (i > 0 && std::isdigit((unsigned char)s[i - 1])) continue;   // 15. Mai, 3.5
            if (i + 1 < s.size() && s[i + 1] == '.') continue;              // an ellipsis ends at its last dot
            if (abbreviation(s, i)) continue;
            // a dot after a one-letter word may begin "d.h." / "z.B." / "e.g.": wait for the next piece
            if (i + 1 >= s.size() && i > 0 && std::isalpha((unsigned char)s[i - 1]) && (i < 2 || !std::isalnum((unsigned char)s[i - 2]))) return std::string::npos;
            return skip_closers(s, i + 1);
        }
    }
    return std::string::npos;
}

// The end of the first clause with at least min_words words, or npos.
static size_t clause_end(const std::string &s, int min_words) {
    int words = 0;
    bool in_word = false;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        const bool wc = std::isalnum(c) || c >= 0x80 || c == '-' || c == '\'';
        if (wc && !in_word) words++;
        in_word = wc;
        // a dash clause: " - " or " – " (the end is after the dash and its space)
        size_t dash_end = 0;
        if (c == ' ' && i + 2 < s.size() && s[i + 1] == '-' && s[i + 2] == ' ') dash_end = i + 2;
        if (c == ' ' && i + 4 < s.size() && s.compare(i + 1, 3, "\xE2\x80\x93") == 0 && s[i + 4] == ' ') dash_end = i + 4;
        const bool sep = c == ',' || c == ';' || c == ':' || dash_end;
        if (!sep || words < min_words) continue;
        if ((c == ',' || c == ':') && i > 0 && std::isdigit((unsigned char)s[i - 1])) {
            if (i + 1 >= s.size()) return std::string::npos;                  // the next piece may be a digit
            if (std::isdigit((unsigned char)s[i + 1])) continue;               // 3,5 / 14:32
        }
        return dash_end ? dash_end : i + 1;
    }
    return std::string::npos;
}

std::vector<std::string> SentenceSplitter::add(const std::string &piece) {
    buf_ += piece;
    std::vector<std::string> out;
    for (;;) {
        size_t e = sentence_end(buf_);
        if (emitted_ == 0 && first_clause_words > 0) {
            size_t c = clause_end(buf_, first_clause_words);
            if (c != std::string::npos && (e == std::string::npos || c < e)) e = c;
        }
        if (e == std::string::npos) break;
        std::string s = trim(buf_.substr(0, e));
        buf_.erase(0, e);
        if (!s.empty()) { out.push_back(s); emitted_++; }
        strip_lead_ = true;
    }
    if (strip_lead_) {
        // terminators that arrive after a sentence was cut ("?" then "!") belong to it: drop them
        size_t k = 0;
        for (size_t k2; k < buf_.size(); k = k2) {
            k2 = skip_closers(buf_, k);
            if (k2 == k && strchr("!?. \n", buf_[k])) k2 = k + 1;
            if (k2 == k) break;
        }
        if (k < buf_.size()) strip_lead_ = false;
        for (size_t i = 0; i < k; i++) if (buf_[i] != ' ' && buf_[i] != '\n') late_ += buf_[i];
        buf_.erase(0, k);
    }
    return out;
}

std::string SentenceSplitter::flush() {
    std::string s = trim(buf_);
    buf_.clear();
    return s;
}

}  // namespace vp
