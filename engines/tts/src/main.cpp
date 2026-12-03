// p40: Phonon 40m TTS for the Raspberry Pi 5.
//   p40 say [--lang L] [--model DIR] [--voice FILE] [-o OUT.wav] [--temp T] [--seed S] [--threads N]
//           [--f32] [--noise-out F.json] [--noise-in F.json] [--no-norm] TEXT
//   p40 chunks [--lang L] [--model DIR] < lines   (each line's chunks as JSON, compared with
//           research/reference/reftool)
// L is de (the default), en, fr, es or pt: the language the text is normalized in, and the
// default model, models/L.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/json.h"
#include "p40/normalize.h"
#include "p40/synth.h"

using namespace p40;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
    try {
        if (argc < 2) { fprintf(stderr, "usage: p40 say [--lang de|en|fr|es|pt] [--model DIR] [--voice FILE] [-o OUT.wav] [--temp T]\n"
                                 "              [--seed S] [--threads N] [--f32] [--noise-out F.json] [--noise-in F.json] [--no-norm] TEXT\n"
                                 "       p40 chunks [--lang L] [--model DIR] < lines\n"
                                 "  --lang: the language the text is normalized in (default de); --model defaults to models/<lang>\n"); return 2; }
        std::string cmd = argv[1];
        std::string model, voice = "models/voices/4Mn9VfG2wsLLEzi5.safetensors", out = "out.wav";
        std::string noise_out, noise_in, text;
        Lang lang = Lang::De;
        float temp = 0.3f; int threads = 4; bool q8 = true, norm = true; uint64_t seed = 4242424242424242ull;
        for (int i = 2; i < argc; i++) {
            std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++i]; };
            if (a == "--model") model = next();
            else if (a == "--lang") {
                std::string code = next();
                if (!parse_lang(code, lang)) throw std::runtime_error("unknown language " + code + " (expected de, en, fr, es or pt)");
            }
            else if (a == "--voice") voice = next();
            else if (a == "-o") out = next();
            else if (a == "--temp") temp = std::stof(next());
            else if (a == "--threads") threads = std::stoi(next());
            else if (a == "--f32") q8 = false;
            else if (a == "--no-norm") norm = false;
            else if (a == "--seed") seed = std::stoull(next());
            else if (a == "--noise-out") noise_out = next();
            else if (a == "--noise-in") noise_in = next();
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (text.empty()) text = a;
            else throw std::runtime_error("a second text: \"" + a + "\" (put a text of several words in quotes)");
        }
        if (model.empty()) model = std::string("models/") + lang_code(lang);
        auto normalizer = [lang](const std::string &t) { return normalize_text(t, lang); };
        if (cmd == "chunks") {  // stdin lines -> one JSON line of chunk token lists each (compare with reftool chunks)
            Synth s(model, 1, true);
            if (norm) s.normalize = normalizer;
            char buf[1 << 16];
            while (fgets(buf, sizeof buf, stdin)) {
                std::string line(buf);
                while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
                try {
                    auto ch = s.chunks(line);
                    printf("[");
                    for (size_t c = 0; c < ch.size(); c++) {
                        printf("%s{\"tokens\":[", c ? "," : "");
                        for (size_t i = 0; i < ch[c].tokens.size(); i++) printf("%s%d", i ? "," : "", ch[c].tokens[i]);
                        printf("],\"fae\":%d,\"budget\":%d}", ch[c].frames_after_eos, ch[c].frame_budget);
                    }
                    printf("]\n");
                } catch (const std::exception &e) { printf("null\n"); }
            }
            return 0;
        }
        if (cmd != "say") throw std::runtime_error("unknown command " + cmd);
        double t0 = now_ms();
        Synth s(model, threads, q8, 0.f, 0);
        double t1 = now_ms();
        if (norm) s.normalize = normalizer;
        s.set_voice(voice);
        double t2 = now_ms();
        Noise noise(temp, seed);
        if (!noise_in.empty()) {
            common::Json j = common::Json::parse(common::read_file(noise_in));
            std::vector<float> v;
            for (auto &e : j.arr) v.push_back((float)e.number());
            if (v.empty()) throw std::runtime_error(noise_in + ": no list of numbers");
            noise.replay(v);
        }
        noise.record = !noise_out.empty();
        std::vector<float> pcm;
        double t3 = now_ms();
        SynthStats st = s.synthesize(text, noise, [&](const float *p, int n) { pcm.insert(pcm.end(), p, p + n); });
        double t4 = now_ms();
        write_wav(out, pcm, kSampleRate);
        double audio_s = pcm.size() / (double)kSampleRate;
        fprintf(stderr, "load %.0f ms, voice %.0f ms; %d chunks, %d frames, %.2f s audio in %.0f ms (RTF %.3f), first audio %.1f ms\n",
                t1 - t0, t2 - t1, st.chunks, st.frames, audio_s, t4 - t3, (t4 - t3) / 1000.0 / audio_s, st.t_first_audio_ms);
        fprintf(stderr, "phases: prefill %.1f ms; per frame: lm %.2f ms, head %.2f ms, mimi %.2f ms\n", st.ms_prefill,
                st.ms_lm / st.frames, st.ms_head / st.frames, st.ms_mimi / st.frames);
        if (!noise_out.empty()) {
            FILE *f = fopen(noise_out.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + noise_out);
            fputc('[', f);
            const auto &d = noise.drawn();
            for (size_t i = 0; i < d.size(); i++) fprintf(f, "%s%.9g", i ? "," : "", d[i]);
            fputs("]\n", f);
            const bool bad = ferror(f) != 0;
            if (fclose(f) != 0 || bad) throw std::runtime_error("cannot write " + noise_out);
        }
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
