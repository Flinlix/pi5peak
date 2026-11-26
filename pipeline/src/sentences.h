// Splits streamed reply text into sentences for TTS, as soon as a sentence is complete.
#pragma once
#include <string>
#include <vector>

namespace vp {

class SentenceSplitter {
public:
    // Append a piece; returns the sentences it completed (trimmed, in order).
    std::vector<std::string> add(const std::string &piece);
    // The rest at the end of the reply (empty if nothing is left).
    std::string flush();
    // The terminators and closing quotes dropped since the last call: they came after the
    // sentence before them was handed out (TTS reads it without them), but they are part of what
    // the listener heard of it.
    std::string take_late() { std::string l; l.swap(late_); return l; }
    // the text after the last sentence handed out (the sentence in progress)
    const std::string &pending() const { return buf_; }
    void reset() { buf_.clear(); late_.clear(); emitted_ = 0; strip_lead_ = false; }
    // the first chunk of a reply may end at a clause (, ; : or a dash) once it has this many
    // words (0: sentences only) - an experiment for the time to first audio
    int first_clause_words = 0;

private:
    std::string buf_;
    std::string late_;
    int emitted_ = 0;
    bool strip_lead_ = false;
};

// A sentence ends at . ! ? or a newline after some letters or digits, except after a digit
// ("am 15. Mai", "3.5") or a known abbreviation ("z.B.", "Dr.", "ca."). Returns the end offset
// (one past the terminator) of the first complete sentence in s, or npos.
size_t sentence_end(const std::string &s);

}  // namespace vp
