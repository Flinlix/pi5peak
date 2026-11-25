// WAV input (mono or first channel; PCM16, PCM32 or float32) and the SentencePiece vocabulary.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace stt {

// Read a WAV file as float samples in [-1, 1]; returns the sample rate.
int read_wav(const std::string &path, std::vector<float> &out);

class Vocab {
public:
    explicit Vocab(const std::string &tokenizer_vocab_path);  // "piece<TAB>score" per line
    int size() const { return (int)pieces_.size(); }
    // The text of tokens is stt::asr_text (stream.h), onnx-asr's rule, which the transcripts use.
    const std::string &piece(int id) const { return pieces_[id]; }
private:
    std::vector<std::string> pieces_;
};

}  // namespace stt
