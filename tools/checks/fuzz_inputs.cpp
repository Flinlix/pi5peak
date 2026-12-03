// Feeds files to the code that reads outside data (tools/checks/fuzz.py makes them). Each must be read, or
// refused with a C++ exception; a crash, a sanitizer report or 10 s on one file is a failure.
//   fuzz_inputs KIND FILE...   prints "FILE" before each, so that the last one printed is the one that failed
//   fuzz_inputs --make KIND FILE   writes a small valid file (pkw and p40w, with the engines' own code)
// With the environment variable PI5PEAK_FUZZ_MODELS=DIR (the repository's root), the kind "text" also
// goes through the two tokenizers of the installed models.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engines/llm/src/gguf.h"
#include "../../engines/llm/src/json.h"
#include "../../engines/llm/src/tokenizer.h"
#include "../../engines/llm/src/tools.h"
#include "../../engines/llm/src/weightfile.h"
#include "../../pipeline/src/sentences.h"
#include "../../pipeline/src/wake.h"
#include "../../engines/stt/src/audio.h"
#include "../../engines/stt/src/ckpt.h"
#include "../../engines/stt/src/model.h"
#include "../../engines/tts/src/json.h"
#include "../../engines/tts/src/model.h"
#include "../../engines/tts/src/normalize.h"
#include "../../engines/tts/src/safetensors.h"
#include "../../engines/tts/src/tokenizer.h"

static volatile uint64_t sink;   // what is read is used, so that the reads are not left out
static void use(const void *p, size_t n) {
    uint64_t h = 0;
    for (size_t i = 0; i < n; i++) h = h * 31 + ((const uint8_t *)p)[i];
    sink = sink + h;
}
[[noreturn]] static void broken(const std::string &what) {   // an answer that must not be, as a crash
    fprintf(stderr, "ERROR: fuzz_inputs: %s\n", what.c_str());
    abort();
}

static void wav(const std::string &f) {
    std::vector<float> x;
    stt::read_wav(f, x);
    use(x.data(), x.size() * sizeof(float));
}
static void ckpt(const std::string &f) {
    stt::TorchCkpt c(f);
    for (auto &kv : c.tensors()) {
        use(kv.second.shape.data(), kv.second.shape.size() * 8);
        try {   // a tensor that cannot be read is refused on its own
            const std::vector<float> v = c.f32(kv.first);
            use(v.data(), v.size() * sizeof(float));
        } catch (const std::exception &) {}
    }
}
static void vocab(const std::string &f) {
    const stt::Vocab v(f);
    for (int i = 0; i < v.size(); i++) use(v.piece(i).data(), v.piece(i).size());
}
static void safetensors(const std::string &f) {
    p40::SafeTensors s(f);
    for (const char *name : {"a", "b", "c"}) {   // the names in fuzz.py's seeds
        try {
            const std::vector<float> v = s.f32(name, 0);
            use(v.data(), v.size() * sizeof(float));
        } catch (const std::exception &) {}
    }
}
static void g4w(const std::string &f) {
    const g4::WeightFile w(f);
    for (const char *name : {"a", "b"})
        if (w.has(name)) use(w.get(name).data, w.get(name).size);
}
static void pkw(const std::string &f) {
    stt::Weights w;
    w.load_file(f);
    use(w.embed.data(), w.embed.size() * sizeof(float));
    use(w.j_out.b.data(), w.j_out.b.size() * sizeof(float));
    sink = sink + w.shape;
    try { w.derive(); } catch (const std::exception &) {}   // the valid file is too small for it, too
}
static void p40w(const std::string &f) {
    p40::Weights w;
    w.load_file(f);
    use(w.text_emb.data(), w.text_emb.size() * sizeof(float));
    use(w.upsample.data(), w.upsample.size() * sizeof(float));
    sink = sink + w.shape;
}
static void make(const std::string &kind, const std::string &f) {
    if (kind == "pkw") {
        stt::Weights w;
        w.fb = {1, 2, 3}; w.embed = {4, 5}; w.j_out.b = {6};
        w.save(f);
    } else {
        p40::Weights w;
        w.flow_layers = 2;
        w.text_emb = {1, 2, 3}; w.upsample = {4, 5};
        w.save(f);
    }
}
static void gguf(const std::string &f) {
    const g4::Gguf g(f);
    for (auto &t : g.tensors()) use(t.data, t.nbytes);
    auto attempt = [](const std::function<void()> &fn) { try { fn(); } catch (const std::exception &) {} };
    for (const char *k : {"s", "i", "f", "as", "ai", "af", "general.alignment"}) {
        attempt([&] { sink = sink + (uint64_t)g.get_int(k); });
        attempt([&] { const float v = g.get_float(k); use(&v, sizeof v); });
        attempt([&] { const std::string v = g.get_str(k); use(v.data(), v.size()); });
        attempt([&] { for (auto &v : g.get_str_arr(k)) use(v.data(), v.size()); });
        attempt([&] { for (int64_t v : g.get_int_arr(k)) sink = sink + (uint64_t)v; });
        attempt([&] { for (float v : g.get_float_arr(k)) use(&v, sizeof v); });
    }
}
// What is parsed and written must be read again as the same: the daemon and the model rely on it.
static void json(const std::string &f) {
    const std::string s = g4::read_file(f);
    try {
        const std::string once = g4::Json::parse(s).dump();   // throws for a number out of range (infinity)
        std::string twice;
        try { twice = g4::Json::parse(once).dump(); } catch (const std::exception &e) { broken(std::string("written JSON is refused: ") + e.what()); }
        if (once != twice) broken("JSON written twice differs");
        const g4::ToolSpec t = g4::ToolSpec::from_json(g4::Json::parse(s));
        use(t.name.data(), t.name.size());
    } catch (const std::exception &) {}
    const p40::Json j = p40::Json::parse(s);
    use(j.str.data(), j.str.size());
}
static void tokenizer(const std::string &f) {
    const p40::Tokenizer t(f);
    const std::string s = t.decode(t.encode("Hallo Welt, \xC3\xA4\xE2\x82\xAC\xF0\x9F\x98\x80\xFF"));
    use(s.data(), s.size());
}
// Text as the transcriber, the model or a client may give it, valid UTF-8 or not
static void text(const std::string &f) {
    const std::string s = g4::read_file(f);
    for (p40::Lang l : {p40::Lang::De, p40::Lang::En, p40::Lang::Fr, p40::Lang::Es, p40::Lang::Pt}) {
        const std::string n = p40::normalize_text(s, l);
        use(n.data(), n.size());
    }
    for (int clause : {0, 4}) {
        vp::SentenceSplitter sp;
        sp.first_clause_words = clause;
        for (size_t i = 0; i < s.size(); i += 3)
            for (auto &x : sp.add(s.substr(i, 3))) use(x.data(), x.size());
        const std::string rest = sp.flush() + sp.take_late();
        use(rest.data(), rest.size());
    }
    const std::string words = vp::fold_words(s);
    if (words.empty() || words.front() != ' ' || words.back() != ' ') broken("fold_words: no space at an end");
    try { sink = sink + vp::has_wake_word(s, vp::parse_wake_words(s)); } catch (const std::exception &) {}
    if (const char *root = getenv("PI5PEAK_FUZZ_MODELS")) {
        static const g4::WeightFile w(std::string(root) + "/llm/models/gemma4-e2b.g4w");
        static const g4::Tokenizer g(w);
        static const p40::Tokenizer p(std::string(root) + "/tts/models/de/tokenizer.json");
        for (int32_t id : p.encode(s)) if (id < 0 || id >= p.n_vocab()) broken("tts tokenizer: no such token " + std::to_string(id));
        for (int32_t id : g.encode(s)) if (id < 0 || id >= g.n_vocab() || g.is_control(id)) broken("llm tokenizer: token " + std::to_string(id));
        // text from outside must not become a control token or one of the tags <|...>, <...|>
        for (int32_t id : g.encode_text(s)) {
            if (id < 0 || id >= g.n_vocab() || g.is_control(id)) broken("llm tokenizer, text from outside: token " + std::to_string(id));
            const std::string piece = g.piece(id);
            if (piece.size() > 3 && piece.front() == '<' && piece.back() == '>' && piece.find('|') != std::string::npos)
                broken("llm tokenizer, text from outside: the tag " + piece);
        }
    }
}

int main(int argc, char **argv) {
    const std::map<std::string, void (*)(const std::string &)> kinds = {
        {"wav", wav}, {"ckpt", ckpt}, {"vocab", vocab}, {"safetensors", safetensors}, {"g4w", g4w}, {"pkw", pkw}, {"p40w", p40w},
        {"gguf", gguf}, {"json", json}, {"tokenizer", tokenizer}, {"text", text}};
    if (argc == 4 && std::string(argv[1]) == "--make" && (std::string(argv[2]) == "pkw" || std::string(argv[2]) == "p40w")) {
        make(argv[2], argv[3]);
        return 0;
    }
    if (argc < 3 || !kinds.count(argv[1])) {
        fprintf(stderr, "usage: fuzz_inputs KIND FILE...\n");
        return 2;
    }
    int read = 0, refused = 0;
    for (int i = 2; i < argc; i++) {
        printf("%s\n", argv[i]);
        fflush(stdout);
        alarm(i == 2 && getenv("PI5PEAK_FUZZ_MODELS") ? 60 : 10);   // the first one may load the models' tokenizers
        try {
            kinds.at(argv[1])(argv[i]);
            read++;
        } catch (const std::exception &) {
            refused++;
        }
    }
    printf("done: %d read, %d refused\n", read, refused);
    return 0;
}
