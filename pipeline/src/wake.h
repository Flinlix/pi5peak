// The wake word (decision 0034): is one of the configured words in a transcript?
#pragma once
#include <string>
#include <vector>

namespace vp {

// The words of a text in lower case, one space before, between and after them (" hey jette "):
// letters (with their accents) and digits make words, everything else separates them. Capitals
// are folded for ASCII and the accented letters of the five languages.
std::string fold_words(const std::string &text);

// "Jette, Yette, hey Pi" -> the folded alternatives. Throws if a text that is not blank names no
// word (e.g. ","); a blank one gives none (off).
std::vector<std::string> parse_wake_words(const std::string &list);

// One of the alternatives is in the text as whole words in a row ("Jettes" is not "Jette").
bool has_wake_word(const std::string &text, const std::vector<std::string> &folded);

}  // namespace vp
