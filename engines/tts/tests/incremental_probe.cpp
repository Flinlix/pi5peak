// Listening probe for speech that starts before its sentence is complete (pipeline research,
// 2026-11-26). For each sentence (one per line) it writes A: the sentence synthesized whole, as
// the pipeline does, and B<W>: an utterance started on the first W words and extended as the
// rest arrives, one word every ms_per_word (the LLM's rate), each frame made just before it is
// played (80 ms) with the text that has arrived by then. Same voice, same noise seed.
//
// usage: incremental_probe model_dir voice.safetensors sentences.txt out_dir ms_per_word W...
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../src/normalize.h"
#include "../src/synth.h"
using namespace p40;

static std::vector<std::string> words_of(const std::string &s) {
    std::vector<std::string> w; std::stringstream ss(s); std::string x;
    while (ss >> x) w.push_back(x);
    return w;
}
static std::string join(const std::vector<std::string> &w, size_t n) {
    std::string o;
    for (size_t i = 0; i < n && i < w.size(); i++) { if (i) o += ' '; o += w[i]; }
    return o;
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: incremental_probe model_dir voice.safetensors sentences.txt out_dir ms_per_word W...\n"); return 2; }
    Synth s(argv[1], 4, true);
    s.set_voice(argv[2]);
    const std::string out = argv[4];
    const double mpw = atof(argv[5]);
    std::vector<int> Ws;
    for (int i = 6; i < argc; i++) Ws.push_back(atoi(argv[i]));
    std::vector<std::string> lines;
    { std::ifstream f(argv[3]); std::string l; while (std::getline(f, l)) if (!l.empty()) lines.push_back(l); }
    const uint64_t seed = 4242;
    std::vector<float> buf(1920);
    for (size_t si = 0; si < lines.size(); si++) {
        const std::string text = normalize_text(lines[si], Lang::De);
        const auto w = words_of(text);
        {   // A: whole
            Noise nz(0.3f, seed + si);
            std::vector<float> pcm;
            auto u = s.start(text, nz);
            for (int n; (n = u->next(buf.data())) > 0;) pcm.insert(pcm.end(), buf.begin(), buf.begin() + n);
            write_wav(out + "/s" + std::to_string(si + 1) + "_A.wav", pcm, 24000);
            printf("s%zu A: %zu words, %.2f s of audio; starts after the whole sentence, %.0f ms of LLM time\n", si + 1, w.size(), pcm.size() / 24000.0, w.size() * mpw);
        }
        for (int W : Ws) {
            if ((size_t)W >= w.size()) continue;
            Noise nz(0.3f, seed + si);
            std::vector<float> pcm;
            size_t have = W;
            auto u = s.start_partial(join(w, have), nz);
            int extends = 0;
            for (int f = 0;; f++) {
                // frame f plays from W*mpw + f*80 ms; the words that have arrived by then
                const double t = W * mpw + f * 80.0;
                size_t avail = std::min(w.size(), (size_t)(t / mpw));
                if (avail > have) { have = avail; u->extend(join(w, have), have == w.size()); extends++; }
                const int n = u->next(buf.data());
                if (n == 0) break;
                pcm.insert(pcm.end(), buf.begin(), buf.begin() + n);
                if (f > 2000) break;
            }
            write_wav(out + "/s" + std::to_string(si + 1) + "_B" + std::to_string(W) + ".wav", pcm, 24000);
            printf("s%zu B%d: %.2f s of audio, %d extends, re-prefill %.0f ms in all; starts after %.0f ms of LLM time (%.0f ms sooner)\n",
                   si + 1, W, pcm.size() / 24000.0, extends, u->stats.ms_prefill, W * mpw, (w.size() - W) * mpw);
        }
    }
}
