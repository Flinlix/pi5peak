#include "wake.h"

#include <algorithm>
#include <stdexcept>

namespace vp {

std::string fold_words(const std::string &text) {
    std::string out = " ";
    auto separate = [&] { if (out.back() != ' ') out += ' '; };
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = text[i], d = i + 1 < text.size() ? text[i + 1] : 0;
        if (c < 0x80) {
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) out += (char)c;
            else if (c >= 'A' && c <= 'Z') out += (char)(c + 32);
            else separate();
            i++;
        } else if (c == 0xC2 && d) {   // U+0080 to U+00BF: the no-break space, «, », ¿, ¡
            separate();
            i += 2;
        } else if (c == 0xC3 && d) {   // U+00C0 to U+00FF
            if (d == 0x97 || d == 0xB7) separate();   // the multiplication and division signs
            else { out += (char)c; out += (char)(d >= 0x80 && d <= 0x9E ? d + 0x20 : d); }
            i += 2;
        } else if (c == 0xC5 && d == 0x92) {   // OE ligature
            out += "\xC5\x93";
            i += 2;
        } else if (c == 0xE2 && d == 0x80 && i + 2 < text.size()) {   // dashes, quotes, the ellipsis
            separate();
            i += 3;
        } else {
            out += (char)c;
            i++;
        }
    }
    separate();
    return out;
}

std::vector<std::string> parse_wake_words(const std::string &list) {
    std::vector<std::string> out;
    for (size_t a = 0; a <= list.size();) {
        const size_t b = std::min(list.find(',', a), list.size());
        const std::string w = fold_words(list.substr(a, b - a));
        if (w != " ") out.push_back(w);
        a = b + 1;
    }
    if (out.empty() && list.find_first_not_of(" \t\r\n") != std::string::npos)
        throw std::runtime_error("wake_word must have a letter or a digit, not \"" + list + "\"");
    return out;
}

bool has_wake_word(const std::string &text, const std::vector<std::string> &folded) {
    const std::string t = fold_words(text);
    for (const std::string &w : folded)
        if (t.find(w) != std::string::npos) return true;
    return false;
}

}  // namespace vp
