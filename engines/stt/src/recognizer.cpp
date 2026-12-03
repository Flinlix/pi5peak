#include "pk/recognizer.h"

#include <dirent.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "ckpt.h"

namespace stt {

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The sizes of everything in the weight file the pipeline uses (Weights::shape), so that no work
// reads beyond a tensor of a damaged file. It changes with the file's version: the error below
// tells the new one, from a file that was just converted. Other precisions (for measurements) are not checked.
static constexpr uint64_t kShapeI8b256 = 0x755b62553b3d8832ull;

static std::string prec_name(Prec p, int block) {
    switch (p) {
        case Prec::F32: return "f32";
        case Prec::F16: return "f16";
        case Prec::Q8W: return "q8w";
        case Prec::I8: return "i8b" + std::to_string(block);
        default: return "q8";
    }
}

Recognizer::Recognizer(const std::string &dir, RecognizerConfig cfg) : cfg_(cfg) {
    const double t0 = now_ms();
    if (cfg_.threads < 1) throw std::runtime_error("recognizer: threads must be >= 1");
    pool_ = std::make_unique<common::ThreadPool>(cfg_.threads, cfg_.first_cpu);
    Ctx c{pool_.get(), cfg_.threads};
    if (cfg_.i8_block < 0) throw std::runtime_error("recognizer: i8_block must be >= 0");
    const std::string wf = dir + "/pk-" + prec_name(cfg_.prec, cfg_.i8_block) + ".pkw";
    if (FILE *f = fopen(wf.c_str(), "rb")) {
        fclose(f);
        w_.load_file(wf);
        if (cfg_.prec == Prec::I8 && cfg_.i8_block == 256 && w_.shape != kShapeI8b256) {
            char found[32]; snprintf(found, sizeof found, "0x%016llx", (unsigned long long)w_.shape);
            throw std::runtime_error(wf + ": its parts have other sizes than the model's (" + found + ") (delete it to make it again from the checkpoint)");
        }
        w_.derive();
    } else {
        TorchCkpt ck(dir + "/model_weights.ckpt");
        w_.load(ck, cfg_.prec, cfg_.i8_block);
        w_.build_pos_tables(c);
        try { w_.save(wf); } catch (const std::exception &ex) { fprintf(stderr, "note: weight file not written (%s)\n", ex.what()); }
    }
    std::string vp;
    if (DIR *d = opendir(dir.c_str())) {
        while (dirent *e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 16 && n.compare(n.size() - 16, 16, "_tokenizer.vocab") == 0) vp = dir + "/" + n;
        }
        closedir(d);
    }
    if (vp.empty()) throw std::runtime_error("no *_tokenizer.vocab in " + dir);
    vocab_ = std::make_unique<Vocab>(vp);
    if (vocab_->size() != kVocab)   // the decoder's tokens are looked up in it
        throw std::runtime_error(vp + " has " + std::to_string(vocab_->size()) + " tokens, not " + std::to_string(kVocab) + " (engines/stt/scripts/fetch-models.sh unpacks it again)");
    enc_ = std::make_unique<Encoder>(w_, c);
    dec_ = std::make_unique<Decoder>(w_, c);
    if (cfg_.warmup) transcribe(std::vector<float>(16000, 0.f));   // touches every weight once
    load_ms = now_ms() - t0;
}

std::unique_ptr<Stream> Recognizer::stream(StreamConfig cfg) const {
    return std::make_unique<Stream>(w_, *enc_, *dec_, *vocab_, cfg);
}

std::string Recognizer::transcribe(const std::vector<float> &a) const {
    const int M = (int)a.size() / kHop + 1, L = (int)a.size() / kHop;
    if (L < 2) throw std::runtime_error("audio too short: needs at least 2 hops (320 samples)");
    std::vector<float> f;
    const double t0 = now_ms();
    mel_frames(w_, a.data(), (int)a.size(), f);
    normalize_features(f, M, L);
    if (g_prof_on) g_prof[P_MEL] += now_ms() - t0;
    std::vector<float> e; int T;
    enc_->forward(f.data(), M, e, T);
    return asr_text(*vocab_, dec_->greedy(e.data(), std::min((L + 7) / 8, T)));
}

void Recognizer::park() const { pool_->park(); }

}  // namespace stt
