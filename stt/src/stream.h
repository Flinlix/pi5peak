// Push-to-talk recognition: audio is pushed while the button is held, partial transcripts come
// from exact re-encodes of the audio so far, and finish() returns the transcript of an exact
// encode of the whole utterance (identical to offline; docs/decisions/0001).
#pragma once
#include <atomic>
#include <string>
#include <vector>

#include "model.h"

namespace stt {

class Vocab;

struct StreamConfig {
    int partial_ms = 0;     // re-encode for a partial after this much new audio (0: no partials)
};

struct StreamStats {
    int partials = 0;
    double ms_partials = 0, ms_final = 0;
};

class Stream {
public:
    Stream(const Weights &w, const Encoder &enc, const Decoder &dec, const Vocab &vocab, StreamConfig cfg);
    void reset();
    void push(const float *x, int n);   // 16 kHz mono samples; computes the complete log-mel frames
    // A partial if due (and allowed); true if the partial text changed.
    bool step(bool partials = true);
    bool partial_now();                 // a partial of all audio so far, now; true if it changed
    const std::string &partial() const { return partial_; }
    std::string finish();               // the end of the audio: final transcript
    void end() { ended_.store(true); cancel_.store(true); }   // no more is needed: finish() is cancelled, too
    void cancel() { cancel_.store(true); }   // ends a running partial between encoder layers (Cancelled); finish() clears it
    // The raw log-mel cache [m][128]: the complete frames after push(), all frames after
    // finish(). For tests (tests/mel_check.cpp checks it against the offline mel_frames).
    const std::vector<float> &mel() const { return mel_; }
    StreamStats stats;

private:
    void compute_mel(bool final);
    std::string transcribe(bool final);
    const Weights &w_;
    const Encoder &enc_;
    const Decoder &dec_;
    const Vocab &vocab_;
    StreamConfig cfg_;
    std::vector<float> audio_;
    std::vector<float> mel_;            // raw log-mel [m][128] of complete frames
    int n_mel_ = 0;
    size_t partial_at_ = 0;             // audio samples covered by the last partial
    std::string partial_;
    std::atomic<bool> cancel_{false}, ended_{false};
};

std::string asr_text(const Vocab &v, const std::vector<int> &ids);

}  // namespace stt
