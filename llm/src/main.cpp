// g4: command line for the engine.
//   g4 bench <model> <conversation.txt> [options]   time to first sentence over a fixed conversation
//   g4 chat  <model> [options]                      interactive chat on stdin
// options: --ctx N --tb N (batch threads) --td N (decode threads) --max N (reply tokens)
//          --temp F --partial (bench: feed each question word by word as STT partials first)
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#include "session.h"

using namespace g4;
namespace g4 { int serve_main(Session &s, const std::string &listen, const std::string &system_prompt, bool eager, int spec_budget, double startup_ms); }

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int run(int argc, char **argv) {
    const double t_start = now_ms();
    if (argc < 3) { fprintf(stderr, "usage: g4 bench|chat|serve|convert <model> [conversation] [options]\n"); return 1; }
    std::string mode = argv[1];
    SessionConfig cfg;
    cfg.model_path = argv[2];
    std::string conv;
    bool partial = false;
    int reps = 1;
    double live_ms = -1, word_ms = 330;
    bool eager = false;
    std::string listen = "127.0.0.1:8765";
    std::string system_prompt = "You are a friendly voice assistant. Your answers are spoken aloud, so reply in short, natural sentences without lists, markdown or emojis.";
    int spec_budget = 48;
    bool wait_warm = true;
    bool stt_norm = false, stt_late = false;
    int ai = 3;
    if (mode == "bench") {
        if (argc < 4) { fprintf(stderr, "usage: g4 bench <model> <conversation.txt> [options]\n"); return 1; }
        conv = argv[ai++];
    }
    std::string conv_out;
    if (mode == "convert") {
        // g4 convert <model.gguf> <assistant.safetensors|-> <out.g4w>
        if (argc < 5) { fprintf(stderr, "usage: g4 convert <model.gguf> <assistant.safetensors|-> <out.g4w>\n"); return 1; }
        if (std::string(argv[3]) != "-") cfg.drafter_path = argv[3];
        conv_out = argv[4];
        cfg.ctx = 64; cfg.kv_cache_dir = "-";
        Session s(cfg);
        s.save_weights(conv_out);
        fprintf(stderr, "wrote %s (drafter: %s) in %.0f ms\n", conv_out.c_str(), s.has_drafter() ? "yes" : "no", now_ms() - t_start);
        return 0;
    }
    cfg.max_reply_tokens = mode == "bench" ? 48 : 512;
    if (mode == "serve") cfg.max_reply_tokens = 400;
    for (; ai < argc; ai++) {
        std::string a = argv[ai];
        auto next = [&]() -> std::string { if (ai + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++ai]; };
        try {
            if (a == "--ctx") cfg.ctx = std::stoi(next());
            else if (a == "--tb") cfg.threads_batch = std::stoi(next());
            else if (a == "--td") cfg.threads_decode = std::stoi(next());
            else if (a == "--max") cfg.max_reply_tokens = std::stoi(next());
            else if (a == "--temp") cfg.temperature = std::stof(next());
            else if (a == "--partial") partial = true;
            else if (a == "--reps") reps = std::stoi(next());
            else if (a == "--live") live_ms = std::stod(next());     // simulate speech: endpoint delay in ms
            else if (a == "--word-ms") word_ms = std::stod(next());
            else if (a == "--eager") eager = true;
            else if (a == "--stt-norm") stt_norm = true;   // bench: partials lowercase without punctuation
            else if (a == "--stt-late") stt_late = true;   // bench: the last word appears only in the final
            else if (a == "--no-stale") cfg.stale_drafts = false;
            else if (a == "--exact-eager") cfg.eager_normalized = false;
            else if (a == "--listen") listen = next();
            else if (a == "--system") system_prompt = next();
            else if (a == "--spec-budget") spec_budget = std::stoi(next());
            else if (a == "--mtp") cfg.drafter_path = next();
            else if (a == "--kmax") cfg.spec_k_max = std::stoi(next());
            else if (a == "--pmin") cfg.spec_p_min = std::stof(next());
            else if (a == "--tv") cfg.threads_verify = std::stoi(next());
            else if (a == "--no-mtp") cfg.use_mtp = false;
            else if (a == "--gemv") cfg.gemv_threads = std::stoi(next());
            else if (a == "--kvdir") cfg.kv_cache_dir = next();
            else if (a == "--mlock") cfg.mlock = true;
            else if (a == "--spec-threads") cfg.spec_threads = std::stoi(next());
            else if (a == "--no-wait-warm") wait_warm = false;
            else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
        } catch (const std::logic_error &) {   // std::stoi / std::stod: not a number, or out of range
            fprintf(stderr, "g4: %s: bad value %s\n", a.c_str(), argv[ai]);
            return 1;
        }
    }
    Session s(cfg);
    const double t_loaded = now_ms();

    if (mode == "bench") {
        std::ifstream f(conv);
        std::string line, sys;
        std::vector<std::string> qs;
        while (std::getline(f, line)) {
            if (line.rfind("#system ", 0) == 0) sys = line.substr(8);
            else if (!line.empty()) qs.push_back(line);
        }
        if (qs.empty()) { fprintf(stderr, "g4 bench: no questions in %s\n", conv.c_str()); return 1; }
        s.begin(sys);
        s.wait_warm();
        const double t_ready = now_ms();
        printf("startup: load %.0f ms, system prompt %.0f ms (%s), total %.0f ms, mtp %s\n", t_loaded - t_start, t_ready - t_loaded,
               s.last_begin_from_snapshot() ? "snapshot" : "decoded", t_ready - t_start, s.has_drafter() ? "on" : "off");
        printf("turn\tq_tok\tprefill_ms\tttft_ms\tttfs_ms\tfirst_sent_tok\tms_per_tok\taccepted\treply\n");
        std::vector<double> ttfs, ttft;
        long acc = 0, dra = 0, sacc = 0, sdra = 0;
        for (int rep = 0; rep < reps; rep++) {
        if (rep > 0) s.begin(sys);
        for (size_t i = 0; i < qs.size(); i++) {
            if (live_ms >= 0) {
                // real-time simulation: STT partials word by word, then the endpoint delay
                std::vector<std::string> words;
                for (size_t p = 0, q; p < qs[i].size(); p = q + 1) {
                    q = qs[i].find(' ', p); if (q == std::string::npos) q = qs[i].size();
                    words.push_back(qs[i].substr(0, q));
                }
                double t_start = now_ms();
                if (stt_late && words.size() > 1) words.pop_back();  // the STT never shows the last word as a partial
                for (size_t w = 0; w < words.size(); w++) {
                    double deadline = t_start + (w + 1) * word_ms + (w + 1 == words.size() ? live_ms : 0);
                    std::string part = words[w];
                    if (stt_norm) {
                        std::string o; for (unsigned char ch : part) if (!(ch < 0x80 && std::ispunct(ch))) o += (char)std::tolower(ch);
                        part = o;
                    }
                    s.user_partial(part);
                    if (eager) s.speculate(part, 64, [&] { return now_ms() >= deadline; });
                    while (now_ms() < deadline) usleep(1000);
                }
            } else if (partial) {
                // STT partials arrive word by word while the user speaks (not timed)
                size_t p = 0;
                while ((p = qs[i].find(' ', p + 1)) != std::string::npos) s.user_partial(qs[i].substr(0, p));
            }
            int first_sent_tok = -1, ntok = 0;
            ReplyStats st = s.reply(qs[i], [&](const std::string &) { ntok++; }, nullptr);
            first_sent_tok = st.t_first_sentence_ms >= 0 ? st.n_first_sentence_tokens : ntok;
            double fs = st.t_first_sentence_ms >= 0 ? st.t_first_sentence_ms : st.t_total_ms;
            double mpt = st.n_generated > 1 ? (st.t_total_ms - st.t_first_text_ms) / (st.n_generated - 1) : 0;
            std::string r = st.text;
            for (auto &c : r) if (c == '\n') c = ' ';
            printf("%zu\t%d\t%.0f\t%.0f\t%.0f\t%d\t%.1f\t%d/%d\tspec %d\t%s\n", i, st.n_prefilled, st.t_prefill_ms, st.t_first_text_ms, fs, first_sent_tok, mpt, st.n_accepted, st.n_drafted, st.n_spec_tokens, r.c_str());
            acc += st.n_accepted; dra += st.n_drafted; sacc += st.n_stale_accepted; sdra += st.n_stale_drafted;
            fflush(stdout);
            ttfs.push_back(fs); ttft.push_back(st.t_first_text_ms);
            s.idle_work();  // decode ahead while the reply would be spoken (not timed)
        }
        }
        if (getenv("G4_DUMP_CACHE")) { s.idle_work(); fprintf(stderr, "---- cache ----\n%s\n---- end ----\n", s.cache_text().c_str()); }
        std::sort(ttfs.begin(), ttfs.end()); std::sort(ttft.begin(), ttft.end());
        double sum = 0; for (double v : ttfs) sum += v;
        printf("P90 ttfs %.0f ms, max %.0f ms, stale drafts accepted %ld/%ld\n", ttfs[(size_t)(ttfs.size() * 0.9)], ttfs.back(), sacc, sdra);
        printf("MEDIAN ttft %.0f ms  ttfs %.0f ms  (mean ttfs %.0f, accepted %ld/%ld, tokens in cache %d)\n", ttft[ttft.size() / 2], ttfs[ttfs.size() / 2], sum / ttfs.size(), acc, dra, s.n_tokens());
        return 0;
    }
    if (mode == "serve") {
        s.begin(system_prompt);
        if (wait_warm) {
            double w = s.wait_warm();
            fprintf(stderr, "g4: weights resident after %.0f ms more%s\n", w, cfg.mlock ? (s.warm_locked() ? " (locked)" : " (mlock failed: raise RLIMIT_MEMLOCK)") : "");
        }
        return serve_main(s, listen, system_prompt, eager, spec_budget, now_ms() - t_start);
    }
    if (mode == "chat") {
        s.begin("You are a friendly voice assistant. Reply in short, natural sentences.");
        fprintf(stderr, "ready after %.0f ms\n", now_ms() - t_start);
        std::string q;
        while (printf("> "), fflush(stdout), std::getline(std::cin, q)) {
            ReplyStats st = s.reply(q, [](const std::string &p) { fputs(p.c_str(), stdout); fflush(stdout); }, nullptr);
            printf("\n[ttft %.0f ms, first sentence %.0f ms, %d tokens, %.1f ms/tok]\n", st.t_first_text_ms, st.t_first_sentence_ms, st.n_generated,
                   st.n_generated > 1 ? (st.t_total_ms - st.t_first_text_ms) / (st.n_generated - 1) : 0.0);
            s.idle_work();
        }
        return 0;
    }
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {   // a bad option value or a model that does not load
        fprintf(stderr, "g4: %s\n", e.what());
        return 1;
    }
}
