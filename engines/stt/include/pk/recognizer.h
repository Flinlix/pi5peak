// pk library entry point: loads parakeet-tdt-0.6b-v3 once and hands out push-to-talk streams.
//   stt::Recognizer r("models/nemo", {.threads = 4, .prec = stt::Prec::I8});
//   auto s = r.stream();  s->push(pcm, n); s->step(); ...  std::string text = s->finish();
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "pk/audio.h"
#include "pk/model.h"
#include "pk/stream.h"
#include "common/threadpool.h"

namespace stt {

struct RecognizerConfig {
    int threads = 4;
    int first_cpu = 0;          // the pool's threads are pinned to first_cpu ..
    Prec prec = Prec::I8;       // encoder precision (I8: int8 encoder and decoder, docs/decisions/0002)
    int i8_block = 256;         // int8 scale block along K (0: whole rows)
    bool warmup = true;         // one encode at load so the first utterance runs at full speed
};

class Recognizer {
public:
    // Loads models/.../pk-<prec>.pkw, or converts model_weights.ckpt into it on the first run.
    Recognizer(const std::string &model_dir, RecognizerConfig cfg = {});
    std::unique_ptr<Stream> stream(StreamConfig cfg = {}) const;
    std::string transcribe(const std::vector<float> &pcm16k) const;   // offline, whole utterance
    // The pool's idle workers sleep at once (another engine runs next on their cores).
    void park() const;
    const Weights &weights() const { return w_; }
    const Encoder &encoder() const { return *enc_; }
    const Decoder &decoder() const { return *dec_; }
    const Vocab &vocab() const { return *vocab_; }
    double load_ms = 0;

private:
    RecognizerConfig cfg_;
    std::unique_ptr<common::ThreadPool> pool_;
    Weights w_;
    std::unique_ptr<Vocab> vocab_;
    std::unique_ptr<Encoder> enc_;
    std::unique_ptr<Decoder> dec_;
};

}  // namespace stt
