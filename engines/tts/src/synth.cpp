// Text -> streamed 24 kHz PCM. prepare_text_prompt, frame_budget and Synth::chunks are a port of
// xn-ptts (https://github.com/gradium-ai/xn-ptts): `prepare_text_prompt` and
// `split_into_best_sentences` with SENTENCE_ENDS (`ptts/src/tts_model.rs`), `frame_budget` and
// `chunks` (`ptts/src/plan.rs`). xn-ptts is MIT OR Apache-2.0; the port is used under the Apache
// License 2.0 (NOTICE).
#include "p40/synth.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common/newfile.h"
#include "p40/normalize.h"
#include "safetensors.h"
#include "common/threadpool.h"
#include "tokenizer.h"

namespace p40 {

// ---------------------------------------------------------------- UTF-8 helpers (approximate Unicode)

static uint32_t decode_utf8(const std::string &s, size_t &i) {
    unsigned char c = s[i];
    int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (i + n > s.size()) n = 1;
    uint32_t cp = n == 1 ? c : n == 2 ? c & 0x1F : n == 3 ? c & 0x0F : c & 0x07;
    for (int k = 1; k < n; k++) cp = (cp << 6) | (s[i + k] & 0x3F);
    i += n;
    return cp;
}
static void encode_utf8(std::string &o, uint32_t c) {
    if (c < 0x80) o += (char)c;
    else if (c < 0x800) { o += (char)(0xC0 | (c >> 6)); o += (char)(0x80 | (c & 63)); }
    else if (c < 0x10000) { o += (char)(0xE0 | (c >> 12)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
    else { o += (char)(0xF0 | (c >> 18)); o += (char)(0x80 | ((c >> 12) & 63)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
}
static bool is_unicode_space(uint32_t c) { return uni_is_whitespace((char32_t)c); }
static bool is_alnum(uint32_t c) { return uni_is_alphanumeric((char32_t)c); }
static std::string upper_first(uint32_t c) {
    std::string o;
    for (char32_t u : uni_to_upper((char32_t)c)) encode_utf8(o, u);
    return o;
}

std::string prepare_text_prompt(const std::string &in, int *frames_after_eos) {
    // trim, then collapse Unicode whitespace runs to one space
    std::vector<std::string> words;
    std::string cur;
    for (size_t i = 0; i < in.size();) {
        size_t st = i;
        uint32_t c = decode_utf8(in, i);
        if (is_unicode_space(c)) { if (!cur.empty()) { words.push_back(cur); cur.clear(); } }
        else cur.append(in, st, i - st);
    }
    if (!cur.empty()) words.push_back(cur);
    if (words.empty()) { if (frames_after_eos) *frames_after_eos = 3; return ""; }
    if (frames_after_eos) *frames_after_eos = words.size() <= 4 ? 3 : 1;
    std::string t;
    for (size_t k = 0; k < words.size(); k++) { if (k) t += ' '; t += words[k]; }
    size_t i = 0;
    uint32_t first = decode_utf8(t, i);
    t = upper_first(first) + t.substr(i);
    // last char
    size_t j = t.size();
    while (j > 0 && ((unsigned char)t[j - 1] & 0xC0) == 0x80) j--;
    if (j > 0) j--;
    size_t jj = j;
    uint32_t last = decode_utf8(t, jj);
    if (is_alnum(last)) {
        uint32_t stop = '.';
        if (last >= 0x900 && last <= 0x97F) stop = 0x964;
        else if ((last >= 0x3040 && last <= 0x30FF) || (last >= 0x3400 && last <= 0x9FFF) || (last >= 0xF900 && last <= 0xFAFF) ||
                 (last >= 0xFF66 && last <= 0xFF9F) || (last >= 0x20000 && last <= 0x2FA1F)) {
            stop = 0x3002;
            if (t.size() >= 2 && j >= 1 && t[j - 1] == ' ') t += ' ';
        }
        encode_utf8(t, stop);
    }
    return t;
}

int frame_budget(int n) { return (int)std::ceil(((double)n / 3.0 + 2.0) * 12.5); }

// str::trim: strip Unicode whitespace at both ends.
static std::string trim(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b) { size_t i = a; uint32_t c = decode_utf8(s, i); if (!is_unicode_space(c)) break; a = i; }
    while (b > a) {
        size_t j = b - 1;
        while (j > a && ((unsigned char)s[j] & 0xC0) == 0x80) j--;
        size_t i = j; uint32_t c = decode_utf8(s, i);
        if (!is_unicode_space(c)) break;
        b = j;
    }
    return s.substr(a, b - a);
}

std::vector<Chunk> Synth::chunks(const std::string &raw) const {
    const int max_tokens = 50;
    std::string text = normalize ? normalize(raw) : raw;
    std::string prepared = trim(prepare_text_prompt(text, nullptr));
    auto toks = tok_->encode(prepared);
    static const char *ends[] = {".", "!", "...", "?", "\xE3\x80\x82", "\xEF\xBC\x81", "\xEF\xBC\x9F", "\xE0\xA5\xA4", "\xD8\x9F"};
    auto is_eos = [&](int32_t t) {
        std::string d = trim(tok_->decode({t}));
        for (auto e : ends) if (d == e) return true;
        return false;
    };
    std::vector<size_t> bounds{0};
    bool prev = false;
    for (size_t i = 0; i < toks.size(); i++) {
        if (is_eos(toks[i])) prev = true;
        else { if (prev) bounds.push_back(i); prev = false; }
    }
    bounds.push_back(toks.size());
    std::vector<std::string> groups;
    std::string cur; size_t cnt = 0;
    for (size_t b = 0; b + 1 < bounds.size(); b++) {
        size_t a = bounds[b], e = bounds[b + 1];
        std::string sent = tok_->decode(std::vector<int32_t>(toks.begin() + a, toks.begin() + e));
        size_t n = e - a;
        if (cur.empty()) { cur = sent; cnt = n; continue; }
        if (cnt + n > (size_t)max_tokens) { groups.push_back(trim(cur)); cur = sent; cnt = n; }
        else { cur += ' '; cur += sent; cnt += n; }
    }
    if (!cur.empty()) groups.push_back(trim(cur));
    std::vector<Chunk> out;
    for (auto &g : groups) {
        Chunk c; c.text = g;
        std::string p = prepare_text_prompt(g, &c.frames_after_eos);
        c.tokens = tok_->encode(p);
        c.frame_budget = frame_budget((int)c.tokens.size());
        out.push_back(std::move(c));
    }
    if (out.empty()) throw std::runtime_error("nothing to synthesize: the text is empty");
    return out;
}

// ---------------------------------------------------------------- noise

Noise::Noise(float temperature, uint64_t seed) : sigma_(std::sqrt(temperature)), rng_(seed) {}

void Noise::fill(float *z, int n) {
    for (int i = 0; i < n; i++) {
        if (!replay_.empty()) { z[i] = replay_[ri_++ % replay_.size()]; }
        else z[i] = (float)(sigma_ * nd_(rng_));
        if (record) drawn_.push_back(z[i]);
    }
}

// ---------------------------------------------------------------- synth

// The pre-converted weights live next to the checkpoint; they are written on first use.
static std::string weight_file_name(const std::string &dir, bool q8, float dd) {
    char b[64]; snprintf(b, sizeof b, "/p40-%s-dd%g.p40w", q8 ? "q8" : "f32", dd);
    return dir + b;
}

// The checkpoint a weight file stands for: its size and an FNV-1a hash of 65 samples of 4 KiB
// spread over it (the start, which holds the tensor index, 63 between and the end), about 0.3 MB read.
static uint64_t checkpoint_hash(const std::string &path, uint64_t &size) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    fseeko(f, 0, SEEK_END);
    size = (uint64_t)ftello(f);
    uint64_t h = 1469598103934665603ull;
    std::vector<uint8_t> b(4096);
    for (int i = 0; i <= 64; i++) {
        const uint64_t off = size > b.size() ? (size - b.size()) / 64 * (uint64_t)i : 0;
        fseeko(f, (off_t)off, SEEK_SET);
        const size_t got = fread(b.data(), 1, b.size(), f);
        for (size_t j = 0; j < got; j++) { h ^= b[j]; h *= 1099511628211ull; }
    }
    fclose(f);
    return h;
}

void Synth::set_threads(int n) { threads_now_ = std::max(1, std::min(n, pool_threads_)); }
void Synth::park() { pool_->park(); }

Synth::Synth(const std::string &dir, int threads, bool flow_q8, float duration_delta, int first_cpu) {
    pool_ = std::make_unique<common::ThreadPool>(threads, first_cpu);
    pool_threads_ = threads;
    threads_now_ = threads;
    Ctx c{pool_.get(), threads, &threads_now_};   // every part reads the current count
    tok_ = std::make_unique<Tokenizer>(dir + "/tokenizer.json");
    const std::string wf = weight_file_name(dir, flow_q8, duration_delta);
    const std::string ckpt = dir + "/model.safetensors";
    uint64_t size = 0;
    const uint64_t hash = checkpoint_hash(ckpt, size);
    bool loaded = false;
    if (FILE *f = fopen(wf.c_str(), "rb")) {
        fclose(f);
        try {
            w_.load_file(wf);
            // the sizes of everything in it (Weights::shape), so that no work reads beyond a tensor
            // of a damaged file: 9 flow layers (40m) and 6 (31M). They change with the file's
            // version: this error tells the new ones, from files just converted
            const uint64_t shape = w_.flow_layers == 9 ? 0xf62c2621a8e327b5ull : w_.flow_layers == 6 ? 0xe3ac9350cabffd20ull : 0;
            if (flow_q8 && w_.shape != shape) {
                char found[32]; snprintf(found, sizeof found, "0x%016llx", (unsigned long long)w_.shape);
                throw std::runtime_error(wf + ": its parts have other sizes than the model's (" + found + ")");
            }
            loaded = w_.source_size == size && w_.source_hash == hash;
            if (!loaded) fprintf(stderr, "note: %s was converted from another checkpoint; converting %s again\n", wf.c_str(), ckpt.c_str());
        } catch (const std::exception &e) {
            fprintf(stderr, "note: %s; converting %s again\n", e.what(), ckpt.c_str());
        }
    }
    if (!loaded) {
        w_ = Weights();
        SafeTensors st(ckpt);
        w_.load(st, duration_delta, flow_q8);
        w_.source_size = size;
        w_.source_hash = hash;
        try { w_.save(wf); } catch (const std::exception &e) { fprintf(stderr, "note: weight file not written (%s)\n", e.what()); }
    }
    lm_ = std::make_unique<FlowLM>(w_, c);
    head_ = std::make_unique<FlowHead>(w_, c);
    ctx_ = c;
}
Synth::~Synth() = default;

// The primed voice prefix (125 rows of K/V in every layer) is cached on disk, keyed by the voice
// file's bytes and the weight variant, so a known voice costs a 4.6 MB read instead of a prefill.
void Synth::set_voice(const std::string &path) {
    SafeTensors v(path);
    auto sw = v.f32("speaker_wavs", 512 * 125);
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void *p, size_t n) { for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t *)p)[i]; h *= 1099511628211ull; } };
    mix(sw.data(), sw.size() * 4);
    mix(&w_.flow_q8, sizeof w_.flow_q8);
    mix(w_.cond.data(), 16);
    mix(&w_.source_size, sizeof w_.source_size);   // the checkpoint: a replaced model primes its voices again
    mix(&w_.source_hash, sizeof w_.source_hash);
    std::string dir;
    if (const char *x = getenv("XDG_CACHE_HOME")) dir = std::string(x) + "/p40";
    else if (const char *home = getenv("HOME")) dir = std::string(home) + "/.cache/p40";
    char name[64]; snprintf(name, sizeof name, "/voice-%016llx.kv", (unsigned long long)h);
    const std::string cache = dir + name;
    // the voice in use stays until the new one is whole: a failure on the way leaves it as it is
    FlowState voice;
    voice.reserve(kVoiceRows, w_.flow_layers);
    auto use = [&] { voice_ = std::move(voice); voice_id_++; have_voice_ = true; };
    const size_t n = (size_t)kVoiceRows * kD;
    // the file ends with a checksum of its rows (FNV-1a over 8 bytes at a time): a damaged one is made again
    auto checksum = [&](const FlowState &st) {
        uint64_t sum = 1469598103934665603ull;
        for (int l = 0; l < w_.flow_layers; l++)
            for (const float *p : {st.K[l], st.V[l]})
                for (size_t i = 0; i < n; i += 2) { uint64_t x; memcpy(&x, p + i, 8); sum ^= x; sum *= 1099511628211ull; }
        return sum;
    };
    if (FILE *f = fopen(cache.c_str(), "rb")) {
        bool ok = true;
        for (int l = 0; l < w_.flow_layers && ok; l++)
            ok = fread(voice.K[l], 4, n, f) == n && fread(voice.V[l], 4, n, f) == n;
        uint64_t sum;
        char extra;
        ok = ok && fread(&sum, 8, 1, f) == 1 && fread(&extra, 1, 1, f) == 0 && sum == checksum(voice);
        fclose(f);
        if (ok) { voice.len = kVoiceRows; use(); return; }
    }
    lm_->prime_voice(voice, sw.data());
    use();
    if (!dir.empty()) {
        std::string cmd_dir = dir;
        mkdir(cmd_dir.substr(0, cmd_dir.rfind('/')).c_str(), 0755);
        mkdir(cmd_dir.c_str(), 0755);
        try {
            common::NewFile file(cache);
            for (int l = 0; l < w_.flow_layers; l++) {
                fwrite(voice_.K[l], 4, n, file.f);
                fwrite(voice_.V[l], 4, n, file.f);
            }
            const uint64_t sum = checksum(voice_);
            fwrite(&sum, 8, 1, file.f);
            file.commit();   // (checks every write)
        } catch (const std::exception &) {}   // it only saves time at the next start
    }
}

// ---------------------------------------------------------------- utterance (frame by frame)

std::unique_ptr<UttState> Synth::take_state() const {
    std::lock_guard<std::mutex> l(states_mu_);
    if (states_.empty()) return std::make_unique<UttState>(w_, ctx_);
    auto st = std::move(states_.back());
    states_.pop_back();
    return st;
}
void Synth::give_state(std::unique_ptr<UttState> st) const {
    std::lock_guard<std::mutex> l(states_mu_);
    states_.push_back(std::move(st));
}

Utterance::Utterance(const Synth &s, std::vector<Chunk> ch, Noise &noise)
    : s_(s), chunks_(std::move(ch)), noise_(noise), us_(s.take_state()), st_(us_->st), mimi_(us_->mimi) {}
Utterance::~Utterance() { s_.give_state(std::move(us_)); }

// The rows a state is made with: the voice, 512 text tokens and 1024 frames (82 s). Its memory
// is not initialized, so only the rows used become resident.
static constexpr int kStateRows = kVoiceRows + 512 + 1024 + 1;

bool Utterance::begin_chunk() {
    if (ci_ >= chunks_.size()) return false;
    const Chunk &c = chunks_[ci_];
    // the voice's rows stay from an earlier utterance with the same voice (an utterance writes
    // only the rows after them)
    const bool voiced = us_->voice == s_.voice_id_;
    st_.len = voiced ? kVoiceRows : 0;
    // an incomplete text has no budget yet: room for 1024 frames until extend(final)
    st_.reserve(std::max(kStateRows, kVoiceRows + (int)c.tokens.size() + (partial_ ? 1024 : c.frame_budget) + 1), s_.w_.flow_layers);
    if (!voiced) {
        for (int l = 0; l < s_.w_.flow_layers; l++) {
            memcpy(st_.K[l], s_.voice_.K[l], (size_t)kVoiceRows * kD * 4);
            memcpy(st_.V[l], s_.voice_.V[l], (size_t)kVoiceRows * kD * 4);
        }
        us_->voice = s_.voice_id_;
    }
    st_.len = kVoiceRows;
    // the text and the first frame's step (BOS) in one batched pass (exact: a row's arithmetic
    // does not depend on the rows beside it); next() takes the step's output
    auto t0 = std::chrono::steady_clock::now();
    s_.lm_->prefill_text_frames(st_, c.tokens.data(), (int)c.tokens.size(), nullptr, 1, h_);
    stats.ms_prefill += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    mimi_.reset();
    have_latent_ = false; have_h_ = true; countdown_ = -1; fade_n_ = 0; frame_ = 0;
    return true;
}

int Utterance::next(float *pcm) {
    for (;;) {
        if (!in_chunk_) {
            if (!begin_chunk()) return 0;
            in_chunk_ = true;
        }
        const Chunk &c = chunks_[ci_];
        if (frame_ >= c.frame_budget || countdown_ == 0) { in_chunk_ = false; ci_++; continue; }
        float h[kD], z[kLatent];
        auto p0 = std::chrono::steady_clock::now();
        if (have_h_) { memcpy(h, h_, sizeof h); have_h_ = false; }   // extend() made this step
        else s_.lm_->step(st_, have_latent_ ? latent_ : nullptr, h);
        auto p1 = std::chrono::steady_clock::now();
        noise_.fill(z, kLatent);
        float eos = s_.head_->sample(h, z, latent_);
        have_latent_ = true;
        if (partial_ || !made_.empty()) made_.insert(made_.end(), latent_, latent_ + kLatent);
        auto p2 = std::chrono::steady_clock::now();
        mimi_.decode(latent_, pcm);
        auto p3 = std::chrono::steady_clock::now();
        stats.ms_lm += std::chrono::duration<double, std::milli>(p1 - p0).count();
        stats.ms_head += std::chrono::duration<double, std::milli>(p2 - p1).count();
        stats.ms_mimi += std::chrono::duration<double, std::milli>(p3 - p2).count();
        for (; fade_n_ < 480; fade_n_++) pcm[fade_n_] *= 0.5f - 0.5f * std::cos((float)M_PI * fade_n_ / 480.f);
        stats.frames++;
        frame_++;
        // EosPolicy: the EOS frame is emitted, then frames_after_eos more (not while the text is
        // incomplete: the model would end at the end of what it has seen)
        if (countdown_ > 0) countdown_--;
        else if (countdown_ < 0 && eos > 4.0f && !partial_) countdown_ = c.frames_after_eos;
        return kFrameSamples;
    }
}

// prepare_text_prompt without the full stop: the text goes on
static std::string prepare_partial(const std::string &text) {
    std::string t = prepare_text_prompt(text, nullptr);
    if (!t.empty() && t.back() == '.' && (text.empty() || trim(text).back() != '.')) t.pop_back();
    // and the stop it adds to other scripts (none of the five languages has one)
    for (const std::string stop : {"\xE0\xA5\xA4", "\xE3\x80\x82"}) {
        auto ends = [&](const std::string &s) { return s.size() >= stop.size() && s.compare(s.size() - stop.size(), stop.size(), stop) == 0; };
        if (!ends(t) || ends(trim(text))) continue;
        t.resize(t.size() - stop.size());
        while (!t.empty() && t.back() == ' ') t.pop_back();   // (and the space before it)
    }
    return t;
}

std::unique_ptr<Utterance> Synth::start_partial(const std::string &text, Noise &noise) const {
    if (!have_voice_) throw std::runtime_error("synthesize: no voice set");
    Chunk c;
    c.text = text;
    c.tokens = tok_->encode(prepare_partial(text));
    c.frame_budget = 1 << 20;   // until extend(final) gives the real one
    auto u = std::unique_ptr<Utterance>(new Utterance(*this, {c}, noise));
    u->partial_ = true;
    u->stats.chunks = 1;
    return u;
}

void Utterance::extend(const std::string &text, bool final) {
    Chunk &c = chunks_[0];
    const std::vector<int32_t> old = c.tokens;   // the text in the state, if the chunk has begun
    c.text = text;
    if (final) {
        c.tokens = s_.tok_->encode(prepare_text_prompt(text, &c.frames_after_eos));
        c.frame_budget = frame_budget((int)c.tokens.size());
        partial_ = false;
    } else {
        c.tokens = s_.tok_->encode(prepare_partial(text));
    }
    if (!in_chunk_) return;   // not begun yet: begin_chunk() prefills the new text
    // the rows from the first text token that changed on are made again: the rest of the text,
    // then the frames made so far as the model's own inputs (BOS, then latents 0..k-1), in one
    // batched pass that also makes the next step (its input latent k-1): next() takes its output.
    // The voice and the text before the change stay (a row depends only on the rows before it).
    const int k = (int)made_.size() / kLatent;
    size_t same = 0;
    while (same < old.size() && same < c.tokens.size() && old[same] == c.tokens[same]) same++;
    auto t0 = std::chrono::steady_clock::now();
    st_.len = kVoiceRows + (int)same;
    st_.reserve(kVoiceRows + (int)c.tokens.size() + std::max(k, partial_ ? 1024 : c.frame_budget) + 1, s_.w_.flow_layers);
    s_.lm_->prefill_text_frames(st_, c.tokens.data() + same, (int)(c.tokens.size() - same), made_.data(), k + 1, h_);
    have_h_ = true;
    stats.ms_prefill += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::unique_ptr<Utterance> Synth::start(const std::string &text, Noise &noise) const {
    if (!have_voice_) throw std::runtime_error("synthesize: no voice set");
    auto u = std::unique_ptr<Utterance>(new Utterance(*this, chunks(text), noise));
    u->stats.chunks = (int)u->chunks_.size();
    return u;
}

SynthStats Synth::synthesize(const std::string &text, Noise &noise,
                             const std::function<void(const float *, int)> &on_pcm,
                             const std::atomic<bool> *cancel) {
    auto t0 = std::chrono::steady_clock::now();
    auto u = start(text, noise);
    std::vector<float> pcm(kFrameSamples);
    for (;;) {
        if (cancel && cancel->load(std::memory_order_relaxed)) break;
        int n = u->next(pcm.data());
        if (!n) break;
        if (u->stats.t_first_audio_ms < 0)
            u->stats.t_first_audio_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        on_pcm(pcm.data(), n);
    }
    return u->stats;
}

void write_wav(const std::string &path, const std::vector<float> &pcm, int rate) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    uint32_t n = (uint32_t)pcm.size(), bytes = n * 2;
    auto u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
    auto u16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
    fwrite("RIFF", 1, 4, f); u32(36 + bytes); fwrite("WAVEfmt ", 1, 8, f);
    u32(16); u16(1); u16(1); u32(rate); u32(rate * 2); u16(2); u16(16);
    fwrite("data", 1, 4, f); u32(bytes);
    for (float x : pcm) {
        float c = std::max(-1.f, std::min(1.f, x));
        int16_t s = (int16_t)(c * 32767.f);
        fwrite(&s, 2, 1, f);
    }
    const bool ok = !ferror(f);
    if (fclose(f) != 0 || !ok) throw std::runtime_error("cannot write all of " + path);
}

}  // namespace p40
