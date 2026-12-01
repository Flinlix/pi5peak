#include "stream.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "audio.h"

namespace stt {

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline int down(int n) { return (n - 1) / 2 + 1; }

// onnx-asr's text rule: drop a leading space and every space not followed by a word character.
// Only the signs below are no word characters here, so others keep the space before them, as in
// "kostet £5" (onnx-asr: "kostet£5"). This is kept (pipeline decision 0042).
static bool word_start(const std::string &s, size_t i) {
    unsigned char c = s[i];
    if (c < 0x80) return isalnum(c) || c == '_';
    static const char *punct[] = {"\xC2\xBF", "\xC2\xA1", "\xC2\xAB", "\xC2\xBB", "\xE2\x80", "\xC2\xB7", "\xC2\xB0", "\xE2\x82"};
    for (auto p : punct) if (s.compare(i, strlen(p), p) == 0) return false;
    return true;
}
std::string asr_text(const Vocab &v, const std::vector<int> &ids) {
    std::string s;
    for (int id : ids) {
        const std::string &p = v.piece(id);
        for (size_t k = 0; k < p.size();) {
            if (p.compare(k, 3, "\xE2\x96\x81") == 0) { s += ' '; k += 3; } else s += p[k++];
        }
    }
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == ' ') {
            if (i == 0) continue;
            if (i + 1 < s.size() && word_start(s, i + 1)) o += ' ';
            continue;
        }
        o += s[i];
    }
    return o;
}

Stream::Stream(const Weights &w, const Encoder &enc, const Decoder &dec, const Vocab &vocab, StreamConfig cfg)
    : w_(w), enc_(enc), dec_(dec), vocab_(vocab), cfg_(cfg) {
    if (cfg_.partial_ms < 0) throw std::runtime_error("stream: partial_ms must be >= 0");
    reset();
}

void Stream::reset() {
    audio_.clear(); mel_.clear(); n_mel_ = 0;
    partial_at_ = 0; partial_.clear();
    cancel_.store(false);
    stats = StreamStats();
}

// The log-mel frames that are complete are computed here, so a caller that pushes without a
// step (the pipeline while it speculates) leaves no backlog for the release.
void Stream::push(const float *x, int n) {
    audio_.insert(audio_.end(), x, x + n);
    compute_mel(false);
}

// Log-mel frames that are complete: frame m needs samples up to 160m + 199 (or the end, if final).
// Computed from a slice starting two hops before the first new frame, so neither the slice's own
// centering padding nor its pre-emphasis edge reaches the frames that are kept. At the end the
// last frames (which see the end padding) are recomputed.
void Stream::compute_mel(bool final) {
    const int N = (int)audio_.size();
    const int M = final ? N / kHop + 1 : (N >= 200 ? (N - 200) / kHop + 1 : 0);
    if (M <= n_mel_ && !final) return;
    const int first = std::min(n_mel_, M);
    const int s0 = std::max(0, kHop * (first - 2));
    std::vector<float> f;
    mel_frames(w_, audio_.data() + s0, N - s0, f);
    const int off = s0 / kHop;
    mel_.resize((size_t)M * kMel);
    for (int m = first; m < M; m++) {
        const size_t k = (size_t)(m - off);
        if ((k + 1) * kMel > f.size()) throw std::runtime_error("stream: mel frame out of range");
        memcpy(&mel_[(size_t)m * kMel], &f[k * kMel], kMel * 4);
    }
    n_mel_ = final ? 0 : M;   // after the final frames, the next push must not reuse them
}

// Exact encode of the audio so far (normalized over all of it) and greedy decoding.
std::string Stream::transcribe(bool final) {
    const int N = (int)audio_.size();
    const int M = N / kHop + 1, L = N / kHop;
    if (L < 2) {
        if (final) throw std::runtime_error("audio too short: needs at least 2 hops (320 samples)");
        return std::string();
    }
    std::vector<float> feats;
    if (final) {
        compute_mel(true);
        feats.assign(mel_.begin(), mel_.begin() + (size_t)M * kMel);
    } else {
        // a partial: every frame recomputed offline over the audio so far, as if it ended here
        // (the cached frames in mel_ are used only by the final, where release time counts)
        mel_frames(w_, audio_.data(), N, feats);
    }
    normalize_features(feats, M, L);
    std::vector<float> e; int T;
    enc_.forward(feats.data(), M, e, T, &cancel_);
    const int valid = std::min((L + 7) / 8, T);
    return asr_text(vocab_, dec_.greedy(e.data(), valid));
}

bool Stream::step(bool partials) {
    if (!partials || cfg_.partial_ms <= 0) return false;
    if (audio_.size() < partial_at_ + (size_t)cfg_.partial_ms * 16) return false;
    return partial_now();
}

bool Stream::partial_now() {
    const double t0 = now_ms();
    partial_at_ = audio_.size();
    std::string p = transcribe(false);
    stats.partials++; stats.ms_partials += now_ms() - t0;
    if (p == partial_) return false;
    partial_ = p;
    return true;
}

std::string Stream::finish() {
    const double t0 = now_ms();
    cancel_.store(false);   // a cancel aimed at a running partial does not stop the final
    if (ended_.load()) cancel_.store(true);   // end() does (it sets ended_ first, so that none is lost)
    std::string f = transcribe(true);
    stats.ms_final = now_ms() - t0;
    return f;
}

}  // namespace stt
