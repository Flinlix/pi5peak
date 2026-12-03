// Gemma 4 tokenizer: SPM-style BPE over raw UTF-8 (spaces as U+2581), merges ranked,
// byte fallback via <0xXX> tokens. Matches llama.cpp's "gemma4" tokenizer.
// The tables are "compiled" (open-addressing hashes over token text and over merge pairs of
// token ids) so that a .g4w can hold them and loading is free: BPE runs on token ids.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace g4 {
class Gguf;
class WeightFile;
class WeightWriter;

class Tokenizer {
public:
    explicit Tokenizer(const Gguf &gguf);       // compiles the tables
    explicit Tokenizer(const WeightFile &w);    // maps "tok.*" blobs, no work
    void save(WeightWriter &w) const;           // the tables must outlive the write

    // Tokenize plain text. Control tokens are never parsed from text; user-defined
    // tokens (tool/channel tags) are, as llama.cpp does with parse_special=false.
    std::vector<int32_t> encode(const std::string &text) const;
    // Text from outside (prompts, transcripts, injected text, tool results): a tag written in it
    // stays text and never becomes the tag token, so it cannot close a turn or a tool response
    // early or forge a call. Text without tags encodes exactly as encode().
    std::vector<int32_t> encode_text(const std::string &text) const;
    // Text of one token as it should be shown (U+2581 -> space, byte tokens -> raw byte).
    std::string piece(int32_t id) const { return std::string((const char *)pc_text_ + pc_off_[id], pc_off_[id + 1] - pc_off_[id]); }
    int32_t id_of(const char *s, size_t n) const;  // -1 if not a token
    int32_t id_of(const std::string &s) const { return id_of(s.data(), s.size()); }
    int n_vocab() const { return n_; }
    bool is_control(int32_t id) const { return types_[id] == 3; }

private:
    struct MergeSlot { uint64_t key; int32_t rank; int32_t result; };
    bool merge(int32_t l, int32_t r, int32_t &rank, int32_t &result) const;
    void bpe_word(const std::string &word, std::vector<int32_t> &out) const;
    void encode_raw(const std::string &raw, std::vector<int32_t> &out) const;   // no tag matching
    int n_ = 0;
    // views (into owned vectors or into the mapped weight file)
    const uint8_t *text_ = nullptr; const uint32_t *off_ = nullptr;      // token text
    const uint8_t *pc_text_ = nullptr; const uint32_t *pc_off_ = nullptr;  // display pieces
    const int32_t *types_ = nullptr;
    const int32_t *hash_ = nullptr; uint32_t hash_mask_ = 0;              // text -> id
    const MergeSlot *merges_ = nullptr; uint32_t merge_mask_ = 0;         // (l, r) -> rank, result
    std::vector<std::pair<std::string, int32_t>> user_defined_;
    // storage when compiled from a GGUF
    std::vector<uint8_t> o_text_, o_pc_text_;
    std::vector<uint32_t> o_off_, o_pc_off_;
    std::vector<int32_t> o_types_, o_hash_;
    std::vector<MergeSlot> o_merges_;
};

}  // namespace g4
