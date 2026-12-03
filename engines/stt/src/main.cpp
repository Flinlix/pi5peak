// pk: parakeet-tdt-0.6b-v3 speech recognition for the Raspberry Pi 5.
//   pk transcribe [--model DIR] [--threads N] file.wav ...      -> "path<TAB>ms<TAB>text"
//   pk eval [--model DIR] [--threads N] [--max N] out.jsonl     -> FLEURS de_de + en_us test
//   pk eos [--model DIR] [--max N] out.jsonl                    -> transcripts cut at the energy end of speech
//   common: --prec f32|f16|q8|q8w|i8[BLOCK] (encoder precision; default i8 = i8256, i80: whole rows),
//           --stream MS (partials every MS of audio)
//   pk enc [--prec P] in.wav out.f32                            -> raw encoder output (STT_PROF=1: stage times)
#include <dirent.h>

#include <fstream>
#include <map>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pk/recognizer.h"
#include "pk/vad.h"

using namespace stt;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Feed audio as push-to-talk would (80 ms blocks, a step after each), then finish.
static std::string transcribe_stream(const Recognizer &r, const std::vector<float> &a, const StreamConfig &cfg, StreamStats &st, std::string &last_partial) {
    auto s = r.stream(cfg);
    const int blk = 1280;
    for (size_t i = 0; i < a.size(); i += blk) {
        s->push(a.data() + i, (int)std::min((size_t)blk, a.size() - i));
        s->step();
    }
    last_partial = s->partial();
    std::string f = s->finish();
    st = s->stats;
    return f;
}

static std::string json_str(const std::string &s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}

// --prec VALUE: f32, f16, q8, q8w, or i8 with an optional block size (i8, i8256, i8b256, i80);
// anything else is refused, so that a typo does not convert and run an f32 encoder.
static Prec parse_prec(const std::string &v, int &i8_block) {
    if (v == "f32") return Prec::F32;
    if (v == "f16") return Prec::F16;
    if (v == "q8") return Prec::Q8;
    if (v == "q8w") return Prec::Q8W;
    if (v.rfind("i8", 0) == 0) {
        std::string b = v.substr(v.compare(0, 3, "i8b") == 0 ? 3 : 2);
        if (b.empty() && v.size() == 2) return Prec::I8;
        if (!b.empty() && b.size() <= 6 && b.find_first_not_of("0123456789") == std::string::npos) { i8_block = std::stoi(b); return Prec::I8; }
    }
    throw std::runtime_error("--prec " + v + ": expected f32, f16, q8, q8w or i8[BLOCK]");
}

int main(int argc, char **argv) {
    try {
        if (argc < 2) { fprintf(stderr, "usage: pk transcribe|eval|eos|enc ...\n"); return 2; }
        std::string cmd = argv[1], model = "models/nemo";
        // checked before the models load (tens of seconds on a first run)
        if (cmd != "transcribe" && cmd != "eval" && cmd != "eos" && cmd != "enc") throw std::runtime_error("unknown command " + cmd);
        int threads = 4, maxn = 1 << 30, i8_block = RecognizerConfig().i8_block;
        Prec prec = Prec::I8;
        bool stream = false; StreamConfig scfg;
        std::vector<std::string> args;
        for (int i = 2; i < argc; i++) {
            std::string a = argv[i];
            auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++i]; };
            if (a == "--model") model = next();
            else if (a == "--threads") threads = std::stoi(next());
            else if (a == "--max") maxn = std::stoi(next());
            else if (a == "--stream") { stream = true; scfg.partial_ms = std::stoi(next()); }
            else if (a == "--prec") prec = parse_prec(next(), i8_block);
            else if (a.size() > 1 && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else args.push_back(a);
        }
        double t0 = now_ms();
        RecognizerConfig rc;
        rc.threads = threads; rc.prec = prec; rc.i8_block = i8_block;
        rc.warmup = cmd != "enc";
        Recognizer e(model, rc);
        fprintf(stderr, "load %.0f ms (warm-up included)\n", now_ms() - t0);
        if (cmd == "enc") {   // raw encoder output of one file, for comparing builds: pk enc in.wav out.f32
            if (args.size() != 2) throw std::runtime_error("enc needs in.wav out.f32");
            std::vector<float> a; read_wav(args[0], a);
            std::vector<float> f; mel_frames(e.weights(), a.data(), (int)a.size(), f);
            const int M = (int)a.size() / kHop + 1, L = (int)a.size() / kHop;
            normalize_features(f, M, L);
            std::vector<float> o; int T;
            g_prof_on = getenv("STT_PROF") != nullptr;
            const int reps = getenv("STT_REPS") ? atoi(getenv("STT_REPS")) : 1;
            for (int r = 0; r < reps; r++) {
                if (r == reps - 1) for (double &v : g_prof) v = 0;
                double t1 = now_ms();
                e.encoder().forward(f.data(), M, o, T);
                fprintf(stderr, "encoder %d frames %.1f ms\n", T, now_ms() - t1);
            }
            if (g_prof_on) prof_report();
            FILE *fo = fopen(args[1].c_str(), "wb");
            if (!fo || fwrite(o.data(), 4, o.size(), fo) != o.size()) throw std::runtime_error("cannot write " + args[1]);
            fclose(fo);
            return 0;
        }
        g_prof_on = getenv("STT_PROF") != nullptr;
        if (cmd == "transcribe") {
            for (auto &p : args) {
                std::vector<float> a;
                int sr = read_wav(p, a);
                if (sr != 16000) throw std::runtime_error(p + ": sample rate " + std::to_string(sr) + ", expected 16000");
                double t1 = now_ms();
                if (stream) {
                    StreamStats st; std::string part;
                    std::string txt = transcribe_stream(e, a, scfg, st, part);
                    printf("%s\t%.0f\t%s\n  partial: %s\n  partials %d (%.0f ms), final %.0f ms\n", p.c_str(), now_ms() - t1, txt.c_str(),
                           part.c_str(), st.partials, st.ms_partials, st.ms_final);
                } else {
                    for (double &v : g_prof) v = 0;
                    std::string txt = e.transcribe(a);
                    printf("%s\t%.0f\t%s\n", p.c_str(), now_ms() - t1, txt.c_str());
                    if (g_prof_on) prof_report();
                }
                fflush(stdout);
            }
        } else if (cmd == "eval") {
            if (args.empty()) throw std::runtime_error("eval needs an output path");
            FILE *out = fopen(args[0].c_str(), "w");
            if (!out) throw std::runtime_error("cannot write " + args[0]);
            for (const char *lang : {"de_de", "en_us"}) {
                std::string dir = std::string("data/fleurs/") + lang + "/test";
                std::vector<std::string> files;
                if (DIR *d = opendir(dir.c_str())) { while (dirent *x = readdir(d)) { std::string n = x->d_name; if (n.size() > 4 && n.substr(n.size() - 4) == ".wav") files.push_back(n); } closedir(d); }
                std::sort(files.begin(), files.end());
                if ((int)files.size() > maxn) files.resize(maxn);
                for (auto &n : files) {
                    std::vector<float> a;
                    read_wav(dir + "/" + n, a);
                    double t1 = now_ms();
                    std::string txt, part; StreamStats st;
                    if (stream) txt = transcribe_stream(e, a, scfg, st, part); else txt = e.transcribe(a);
                    double dt = now_ms() - t1;
                    fprintf(out, "{\"id\": %s, \"text\": %s, \"partial\": %s, \"sec\": %.3f, \"dur\": %.3f, \"final_ms\": %.1f, \"partials\": %d}\n",
                            json_str(std::string(lang) + "/" + n).c_str(), json_str(txt).c_str(), json_str(part).c_str(), dt / 1000, a.size() / 16000.0,
                            st.ms_final, st.partials);
                    fflush(out);
                }
            }
            fclose(out);
        } else if (cmd == "eos") {
            // per utterance: the transcript of the whole clip and of the clip cut at the energy
            // end of speech plus a hangover (what the pipeline could use as the final early)
            if (args.empty()) throw std::runtime_error("eos needs an output path");
            const int hang = getenv("STT_HANG_MS") ? atoi(getenv("STT_HANG_MS")) : 200;
            std::map<std::string, std::string> known;   // STT_FULL=eval.jsonl: whole-clip transcripts
            if (const char *kf = getenv("STT_FULL")) {
                std::ifstream f(kf);
                std::string line;
                while (std::getline(f, line)) {
                    auto pick = [&](const char *key) {   // "key": "value" (the eval's own JSON lines)
                        size_t k = line.find(std::string("\"") + key + "\": \"");
                        if (k == std::string::npos) return std::string();
                        std::string v; size_t i = k + strlen(key) + 5;
                        for (; i < line.size() && line[i] != '"'; i++) {
                            if (line[i] == '\\' && i + 1 < line.size()) { i++; v += line[i] == 'n' ? '\n' : line[i]; } else v += line[i];
                        }
                        return v;
                    };
                    known[pick("id")] = pick("text");
                }
            }
            FILE *out = fopen(args[0].c_str(), "w");
            if (!out) throw std::runtime_error("cannot write " + args[0]);
            for (const char *lang : {"de_de", "en_us"}) {
                std::string dir = std::string("data/fleurs/") + lang + "/test";
                std::vector<std::string> files;
                if (DIR *d = opendir(dir.c_str())) { while (dirent *x = readdir(d)) { std::string n = x->d_name; if (n.size() > 4 && n.substr(n.size() - 4) == ".wav") files.push_back(n); } closedir(d); }
                std::sort(files.begin(), files.end());
                if ((int)files.size() > maxn) files.resize(maxn);
                for (auto &n : files) {
                    std::vector<float> a; read_wav(dir + "/" + n, a);
                    EnergyVad v; v.push(a.data(), (int)a.size());
                    const size_t cut = std::min(a.size(), (size_t)(v.speech_end() + hang * 16));
                    // the whole clip's transcript: from an earlier eval of the same engine if given
                    const std::string id = std::string(lang) + "/" + n;
                    std::string full = known.count(id) ? known[id] : e.transcribe(a);
                    std::vector<float> c(a.begin(), a.begin() + std::max<size_t>(cut, 640));
                    std::string early = cut >= a.size() ? full : e.transcribe(c);
                    fprintf(out, "{\"id\": %s, \"text\": %s, \"full\": %s, \"eos_s\": %.3f, \"dur\": %.3f, \"same\": %s}\n", json_str(std::string(lang) + "/" + n).c_str(),
                            json_str(early).c_str(), json_str(full).c_str(), cut / 16000.0, a.size() / 16000.0, early == full ? "true" : "false");
                    fflush(out);
                }
            }
            fclose(out);
        } else throw std::runtime_error("unknown command " + cmd);
        return 0;
    } catch (const std::exception &ex) {
        fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
