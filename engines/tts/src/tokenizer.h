// Phonon's tokenizer: SentencePiece-style Unigram over 4000 pieces with byte fallback, exactly as
// the HF `tokenizers` Unigram model with the Metaspace pre-tokenizer (prepend "▁", split before
// every "▁") encodes it, without special tokens.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace p40 {

class Tokenizer {
public:
    explicit Tokenizer(const std::string &tokenizer_json_path);
    std::vector<int32_t> encode(const std::string &text) const;
    // Decoded text of ids (Metaspace + byte fallback + fuse; the leading space is stripped).
    std::string decode(const std::vector<int32_t> &ids) const;
    int n_vocab() const { return (int)pieces_.size(); }
    const std::string &piece(int id) const { return pieces_[id]; }

private:
    void encode_word(const std::string &w, std::vector<int32_t> &out) const;
    std::vector<std::string> pieces_;
    std::vector<double> scores_;
    std::unordered_map<std::string, int32_t> ids_;
    size_t max_len_ = 0;
    double unk_score_ = 0;
    int32_t unk_id_ = 0;
    int32_t byte_id_[256];
};

}  // namespace p40
