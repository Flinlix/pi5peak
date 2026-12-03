// pi5peak: the push-to-talk voice pipeline.
//   pi5peak serve [--socket PATH]               the daemon for one client of the Python adapter
//                                              (docs/reference/protocol.md); default $XDG_RUNTIME_DIR/pi5peak.sock
//   pi5peak bench [options] q1.wav q2.wav ...   each file is spoken into the pipeline in real time
//                                              (press, audio, release) as one turn of a conversation;
//                                              prints the time to first audio and its breakdown
//   pi5peak --version
// bench options: --system FILE  --partial MS (0: no partials)  --no-spec
//   --delay MS (device output latency of the null sink)  --max N (reply tokens)
//   --interrupt MS (press again MS after the first audio of each reply)  --tools (the registry
//   policy with two test tools)  --gap MS (pause after each turn)  --clause N (TTS may start
//   at the first clause of N words)  --no-boost (no first chunk on all cores)  --tts-threads N
//   (TTS threads, with --no-boost only)  --llm-decode N (LLM decode, verify and draft threads)
//   --lang L (de, en, fr, es or pt: the TTS model and its normalization; the reply language is
//   the prompt's, see --system)  --voice FILE (the reply voice, a .safetensors)  --mlock (lock
//   the LLM's hot weights in memory)  --no-stale (a missed speculation is not verified as
//   drafts)
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "pipeline.h"

using namespace vp;

// the benchmark's prompt (decision 0003; tool turns are measured with bench/tools_system.txt)
static const char *kDefaultSystem =
    "Du bist ein freundlicher Sprachassistent. Antworte kurz, in ganzen Sätzen und auf Deutsch. "
    "Verwende keine Aufzählungen, kein Markdown und keine Emojis.";

static std::string read_text(const std::string &p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("cannot read " + p);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

static double median(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return x < 0; }), v.end());
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

static std::vector<g4::ToolSpec> bench_tools() {
    const char *j = R"([
 {"name": "get_time", "description": "Gibt die aktuelle Uhrzeit zurück.", "parameters": {"type": "object", "properties": {}}},
 {"name": "set_timer", "description": "Startet einen Timer.", "parameters": {"type": "object", "properties": {"minutes": {"type": "integer", "description": "Dauer in Minuten"}}, "required": ["minutes"]}}
])";
    std::vector<g4::ToolSpec> v;
    for (auto &t : common::Json::parse(j).arr) v.push_back(g4::ToolSpec::from_json(t));
    return v;
}

// NullSink that also keeps the turn's audio as written (bench --save: listening checks)
class SavingSink : public NullSink {
public:
    explicit SavingSink(double delay_ms) : NullSink(delay_ms) {}
    bool write(const float *pcm, int n) override {
        if (!NullSink::write(pcm, n)) return false;
        std::lock_guard<std::mutex> l(m_);
        pcm_.insert(pcm_.end(), pcm, pcm + n);
        return true;
    }
    void start_turn() override { NullSink::start_turn(); std::lock_guard<std::mutex> l(m_); pcm_.clear(); }
    std::vector<float> take() { std::lock_guard<std::mutex> l(m_); std::vector<float> v; v.swap(pcm_); return v; }
private:
    std::mutex m_;
    std::vector<float> pcm_;
};

int bench(int argc, char **argv) {
    Config cfg;
    cfg.system_prompt = kDefaultSystem;
    cfg.max_reply_tokens = 120;
    double delay_ms = 0, interrupt_ms = -1, gap_ms = 800;
    std::string save_dir;
    std::vector<std::string> files;
    for (int i = 0; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++i]; };
        if (a == "--system") cfg.system_prompt = read_text(next());
        else if (a == "--partial") cfg.partial_ms = std::stoi(next());
        else if (a == "--no-spec") cfg.speculate = false;
        else if (a == "--no-trim") cfg.trim_leading_silence = false;
        else if (a == "--mlock") cfg.mlock = true;
        else if (a == "--no-stale") cfg.spec_stale_drafts = false;
        else if (a == "--partial-gap") cfg.partial_gap_ms = std::stoi(next());
        else if (a == "--no-park") cfg.park_pools = false;
        else if (a == "--start-bytes") cfg.incremental_bytes = std::stoi(next());
        else if (a == "--start-lead") cfg.start_lead_tokens = std::stoi(next());
        else if (a == "--vad") cfg.mode = "vad";
        else if (a == "--vad-end") cfg.vad_end_ms = std::stoi(next());
        else if (a == "--vad-unchanged") cfg.vad_unchanged_ms = std::stoi(next());
        else if (a == "--wake-word") cfg.wake_word = next();
        else if (a == "--delay") delay_ms = std::stod(next());
        else if (a == "--max") cfg.max_reply_tokens = std::stoi(next());
        else if (a == "--interrupt") interrupt_ms = std::stod(next());
        else if (a == "--gap") gap_ms = std::stod(next());
        else if (a == "--clause") cfg.first_clause_words = std::stoi(next());
        else if (a == "--incremental") cfg.incremental_words = std::stoi(next());
        else if (a == "--save") save_dir = next();
        else if (a == "--no-boost") cfg.tts_boost = false;
        else if (a == "--tts-threads") { cfg.tts_threads = std::stoi(next()); cfg.tts_first_cpu = 4 - cfg.tts_threads; }
        else if (a == "--llm-decode") cfg.llm_threads_decode = cfg.llm_threads_verify = cfg.llm_threads_draft = std::stoi(next());
        else if (a == "--lang") cfg.language = next();
        else if (a == "--voice") cfg.voice = next();
        else if (a == "--tools") {
            cfg.tools = bench_tools();
            cfg.system_prompt += " Nutze die verfügbaren Werkzeuge, wenn sie helfen.";
            cfg.tool_options.policy = g4::ToolPolicy::Registry;
            cfg.tool_options.runner = [](const g4::ToolCall &c) -> std::string {
                if (c.name == "get_time") return "14:32";
                if (c.name == "set_timer") return "{\"ok\": true}";
                return "{\"error\": \"unknown_tool\"}";
            };
        } else if (a.rfind("--", 0) == 0) throw std::runtime_error("unknown option " + a);
        else files.push_back(a);
    }
    if (files.empty()) throw std::runtime_error("bench needs question WAV files");
    // the boost renders with its own pool (4 threads for the first chunk, then 1): the option
    // would be ignored and the header would print a thread count that did not run
    if (cfg.tts_boost && (cfg.tts_threads != Config().tts_threads || cfg.tts_first_cpu != Config().tts_first_cpu))
        throw std::runtime_error("--tts-threads needs --no-boost (the boost runs its own pool of 4)");
    SavingSink sink(delay_ms);
    std::mutex m; std::condition_variable cv;   // before the pipeline, whose threads use them until it ends
    std::vector<TurnStats> turns;
    Pipeline p(cfg, sink);
    fprintf(stderr, "load %.0f ms\n", p.load_ms);
    p.on_turn = [&](const TurnStats &t) { std::lock_guard<std::mutex> l(m); turns.push_back(t); cv.notify_all(); };
    p.on_error = [&](const std::string &e) { fprintf(stderr, "error: %s\n", e.c_str()); };
    p.start();
    printf("turn\taudio_s\tpartials\tstt_ms\tfirst_text_ms\tfirst_sentence_ms\ttts_first_ms\tTTFA_ms\tspec_tok\tstart\tunderruns\tstop\tstale\tfinal_start_ms\tstt_final_ms\ttranscript\treply\tlast_partial\tspeech_end_ms\ttts_frame_ms\n");
    const std::string tts = cfg.tts_boost ? "tts boost (4 threads for the first chunk, then 1)" : "tts threads " + std::to_string(cfg.tts_threads);
    fprintf(stderr, "partial %d ms, speculate %d, %s, llm decode %d\n", cfg.partial_ms, cfg.speculate, tts.c_str(), cfg.llm_threads_decode);
    fprintf(stderr, "incremental first sentence from %d words\n", cfg.incremental_words);
    for (size_t q = 0; q < files.size(); q++) {
        std::vector<float> a;
        int sr = stt::read_wav(files[q], a);
        if (sr != 16000) throw std::runtime_error(files[q] + ": needs 16 kHz");
        const size_t n_before = turns.size();
        const bool vad = cfg.mode == "vad";
        if (!vad) p.press();
        auto t0 = std::chrono::steady_clock::now();
        // 20 ms blocks, as the capture's periods deliver them (alsa.h), each when its last sample
        // would have been recorded: the release comes at the end of the file. Hands-free (--vad):
        // no press or release; the question, then silence, as a microphone goes on recording,
        // until the turn ends, and then vad_tail_ms and 200 ms more before the next question
        const size_t blk = 320;
        size_t sent = 0;
        auto feed = [&](const float *x, size_t n) {
            std::this_thread::sleep_until(t0 + std::chrono::microseconds((int64_t)((sent + n) * 1e6 / 16000)));
            p.audio(x, (int)n);
            sent += n;
        };
        std::vector<float> quiet(blk, 0.f);
        if (vad && q == 0) for (int i = 0; i < 25; i++) feed(quiet.data(), blk);   // the VAD's noise floor
        for (size_t i = 0; i < a.size(); i += blk) feed(a.data() + i, std::min(blk, a.size() - i));
        const auto old_first = sink.first_audible();
        if (!vad) p.release();
        if (vad) {
            for (;;) {
                { std::lock_guard<std::mutex> l(m); if (turns.size() > n_before) break; }
                feed(quiet.data(), blk);
            }
            for (int i = 0; i < (cfg.vad_tail_ms + 200) / 20; i++) feed(quiet.data(), blk);
        }
        if (interrupt_ms >= 0) {
            // barge in: press again a while after this reply's first audio, then release at once
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                std::lock_guard<std::mutex> l(m);
                const auto fa = sink.first_audible();
                if (turns.size() > n_before || (fa != Clock::time_point{} && fa != old_first)) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds((int)interrupt_ms));
            p.press();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            std::vector<float> sil(3200, 0.f);
            p.audio(sil.data(), (int)sil.size());
            p.release();
        }
        TurnStats t;
        {
            std::unique_lock<std::mutex> l(m);
            cv.wait(l, [&] { return turns.size() > n_before; });
            t = turns[n_before];
        }
        printf("%d\t%.2f\t%d\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%d\t%s\t%d\t%s\t%d/%d\t%.0f\t%.0f\t%s\t%s\t%s\t%.0f\t%.1f\n", t.turn, t.audio_s, t.partials, t.stt_ms, t.first_text_ms, t.first_sentence_ms,
               t.tts_first_ms, t.audible_ms, t.spec_tokens, t.incremental_words ? ("inc" + std::to_string(t.incremental_words) + "@" + std::to_string(t.incremental_bytes) + (t.incremental_fragment ? "f" : "") + "b" + std::to_string((int)t.token_ms)).c_str() : "-", t.underruns, (t.interrupted ? "interrupted:" + t.heard : t.stop).c_str(),
               t.stale_accepted, t.stale_drafted, t.final_start_ms, t.stt_final_ms, t.transcript.c_str(), t.reply.c_str(), t.last_partial.c_str(), t.speech_end_ms, t.tts_frame_ms);
        fflush(stdout);
        if (!save_dir.empty()) {   // the reply as it was played (its gaps left out)
            char name[32]; snprintf(name, sizeof name, "/turn%02d.wav", t.turn);
            p40::write_wav(save_dir + name, sink.take(), Sink::kRate);
        }
        if (interrupt_ms >= 0) {   // the barge-in turn (silence: no speech)
            std::unique_lock<std::mutex> l(m);
            cv.wait_for(l, std::chrono::seconds(30), [&] { return turns.size() > n_before + 1; });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds((int)gap_ms));
    }
    std::vector<double> stt, ft, fs, tf, au, trim;
    int hits = 0;
    for (auto &t : turns) {
        if (t.transcript.empty()) continue;
        trim.push_back(t.silence_trimmed_ms);
        stt.push_back(t.stt_ms); ft.push_back(t.first_text_ms); fs.push_back(t.first_sentence_ms); tf.push_back(t.tts_first_ms); au.push_back(t.audible_ms);
        hits += t.spec_tokens > 0;
    }
    printf("MEDIAN stt %.0f ms, first text %.0f ms, first sentence %.0f ms, tts first %.0f ms, TTFA %.0f ms (speculation hits %d/%zu; silence trimmed %.0f ms)\n",
           median(stt), median(ft), median(fs), median(tf), median(au), hits, stt.size(), median(trim));
    return 0;
}

namespace vp { int serve_main(const std::string &socket_path); }

#ifndef PI5PEAK_VERSION
#define PI5PEAK_VERSION "unknown"
#endif

int main(int argc, char **argv) {
    try {
        if (argc < 2) { fprintf(stderr, "usage: pi5peak serve [--socket PATH] | pi5peak bench [options] q.wav ... | pi5peak --version\n"
                                "bench options: --system FILE --partial MS --no-spec --delay MS --max N --interrupt MS\n"
                                "  --start-bytes N --start-lead TOKENS --partial-gap MS --no-park --vad --vad-end MS --vad-unchanged MS --wake-word WORD\n"
                                "  --tools --gap MS --clause N --incremental N --save DIR --no-trim --no-boost --tts-threads N --llm-decode N\n"
                                "  --lang L --voice FILE --mlock --no-stale\n"); return 2; }
        std::string cmd = argv[1];
        if (cmd == "--version") { printf("pi5peak %s\n", PI5PEAK_VERSION); return 0; }
        if (cmd == "bench") return bench(argc - 2, argv + 2);
        if (cmd == "serve") {
            // default: the user's runtime folder (private), else a per-user name in /tmp
            const char *run = getenv("XDG_RUNTIME_DIR");
            std::string sock = run && *run ? std::string(run) + "/pi5peak.sock" : "/tmp/pi5peak-" + std::to_string(getuid()) + ".sock";
            for (int i = 2; i < argc; i++) {
                if (std::string(argv[i]) == "--socket" && i + 1 < argc) sock = argv[++i];
                else throw std::runtime_error(std::string("serve: unknown option ") + argv[i]);
            }
            return vp::serve_main(sock);
        }
        throw std::runtime_error("unknown command " + cmd);
    } catch (const std::exception &e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
