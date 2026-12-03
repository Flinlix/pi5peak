// pi5peak serve: the daemon the Python adapter talks to, over a Unix socket, one JSON object per
// line (docs/reference/protocol.md). The adapter connects and sends {"type": "config", ...}; the engines
// load and the daemon answers {"type": "ready"}. Devices, button, prompt, tools and policies all
// come from that config. The daemon serves one connection and ends when it closes, so a client
// that goes away (or crashes) does not leave the engines loaded.
#include <csignal>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <initializer_list>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>

#include "common/json.h"
#include "alsa.h"
#include "gpio.h"
#include "pipeline.h"

namespace vp {

using common::Json;

namespace {
Json J() { Json o; o.kind = Json::Obj; return o; }
Json S(const std::string &s) { return Json::str_of(s); }
Json N(double v, bool integer = false) { Json o; o.kind = Json::Num; o.num = v; o.integer = integer; return o; }
Json B(bool v) { Json o; o.kind = Json::Bool; o.b = v; return o; }
void put(Json &o, const std::string &k, Json v) { o.obj.emplace_back(k, std::move(v)); }

// The keys of one JSON object of a message: a value of the wrong type (and, with only(), an
// unknown key) is refused with its key named, e.g. "config: playback.channels must be an integer".
// A null value counts as absent.
struct Keys {
    const Json &j;
    std::string ctx;           // the message: "config", "begin", ...
    std::string path = "";     // the object inside it: "" or "playback."

    const Json *opt(const char *k) const { const Json *v = j.find(k); return v && v->kind != Json::Null ? v : nullptr; }
    [[noreturn]] void bad(const char *k, const std::string &what) const { throw std::runtime_error(ctx + ": " + path + k + " must be " + what); }
    std::string str(const char *k, const std::string &d) const {
        const Json *v = opt(k);
        if (!v) return d;
        if (v->kind != Json::Str) bad(k, "a string");
        return v->str;
    }
    int integer(const char *k, int d, int lo = INT_MIN, int hi = INT_MAX) const {
        const Json *v = opt(k);
        if (!v) return d;
        if (v->kind != Json::Num || !std::isfinite(v->num) || v->num != std::floor(v->num) || v->num < lo || v->num > hi) {
            if (lo == INT_MIN && hi == INT_MAX) bad(k, "an integer");
            bad(k, "an integer from " + std::to_string(lo) + " to " + std::to_string(hi));
        }
        return (int)v->num;
    }
    double positive(const char *k, double d) const {
        const Json *v = opt(k);
        if (!v) return d;
        if (v->kind != Json::Num || !std::isfinite(v->num) || v->num <= 0) bad(k, "a number above 0");
        return v->num;
    }
    bool flag(const char *k, bool d) const {
        const Json *v = opt(k);
        if (!v) return d;
        if (v->kind != Json::Bool) bad(k, "true or false");
        return v->b;
    }
    const Json *object(const char *k) const {
        const Json *v = opt(k);
        if (v && v->kind != Json::Obj) bad(k, "an object");
        return v;
    }
    // tool specs (see ToolSpec::from_json); a bad one is named by its index
    std::vector<g4::ToolSpec> tools(const char *k) const {
        std::vector<g4::ToolSpec> out;
        const Json *v = opt(k);
        if (!v) return out;
        if (v->kind != Json::Arr) bad(k, "a list of tool specs");
        for (size_t i = 0; i < v->arr.size(); i++) {
            try {
                out.push_back(g4::ToolSpec::from_json(v->arr[i]));
            } catch (const std::exception &e) {
                throw std::runtime_error(ctx + ": " + path + k + "[" + std::to_string(i) + "]: " + e.what());
            }
        }
        return out;
    }
    // a key that is not read would be dropped silently (a misspelt one, say): refused instead
    void only(std::initializer_list<const char *> known) const {
        for (auto &kv : j.obj) {
            bool ok = false;
            for (const char *k : known) ok = ok || kv.first == k;
            if (!ok) throw std::runtime_error(ctx + ": unknown key \"" + path + kv.first + "\"");
        }
    }
};

static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
std::string b64(const uint8_t *p, size_t n) {
    std::string o;
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = p[i] << 16 | (i + 1 < n ? p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        o += kB64[v >> 18 & 63]; o += kB64[v >> 12 & 63];
        o += i + 1 < n ? kB64[v >> 6 & 63] : '='; o += i + 2 < n ? kB64[v & 63] : '=';
    }
    return o;
}
std::vector<uint8_t> unb64(const std::string &s) {
    std::vector<uint8_t> o;
    uint32_t v = 0; int bits = 0;
    for (char c : s) {
        const char *p = strchr(kB64, c);
        if (!p || !c) continue;
        v = v << 6 | (uint32_t)(p - kB64); bits += 6;
        if (bits >= 8) { bits -= 8; o.push_back((uint8_t)(v >> bits)); }
    }
    return o;
}

// Plays into the socket: PCM chunks go to the adapter, which plays them; the position is the
// real-time estimate of a NullSink.
class SocketSink : public NullSink {
public:
    explicit SocketSink(std::function<void(const float *, int)> send) : NullSink(0, 0.5), send_(std::move(send)) {}
    bool write(const float *pcm, int n) override {
        if (!NullSink::write(pcm, n)) return false;
        send_(pcm, n);
        return true;
    }
private:
    std::function<void(const float *, int)> send_;
};

// A client that takes nothing for kSendLimitS is cut off: its full socket would hold up the button,
// the microphone and the commands, which all have something to send. (After a message sent in
// part nothing more can follow.)
struct Conn {
    static constexpr int kSendLimitS = 30;
    int fd = -1;
    bool broken = false;
    std::mutex wm;
    bool send(const Json &j) {
        std::string s = j.dump() + "\n";
        std::lock_guard<std::mutex> l(wm);
        size_t o = 0;
        while (!broken && o < s.size()) {
            ssize_t w = ::write(fd, s.data() + o, s.size() - o);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
                    fprintf(stderr, "pi5peak: the client took nothing for %d s: its connection ends\n", kSendLimitS);
                broken = true;
                ::shutdown(fd, SHUT_RDWR);   // the main thread's read ends, and the daemon with it
                break;
            }
            o += (size_t)w;
        }
        return !broken;
    }
};

// tool calls waiting for the adapter's result
struct ToolWait {
    std::mutex m;
    std::condition_variable cv;
    std::set<std::string> waiting;                  // the ids of the calls in flight
    std::map<std::string, std::string> results;     // their first answers
    // calls that ended without their result (not_run after a press, tool_timeout): a result that
    // comes later is expected (under registry the function runs to its end) and dropped quietly;
    // the last 256 are kept
    std::set<std::string> ended;
    std::deque<std::string> ended_order;
    enum class Answer { Taken, Late, Refused };
    // An answer to a call. Refused: an unknown id, or a second answer (the first counts). Under m.
    Answer answer(const std::string &id, const std::string &result) {
        if (ended.count(id)) return Answer::Late;
        if (!waiting.count(id)) return Answer::Refused;
        if (!results.emplace(id, result).second) return Answer::Refused;
        cv.notify_all();
        return Answer::Taken;
    }
    void end_unanswered(const std::string &id) {
        if (!ended.insert(id).second) return;
        ended_order.push_back(id);
        if (ended_order.size() > 256) { ended.erase(ended_order.front()); ended_order.pop_front(); }
    }
};

std::string wait_result(Conn &c, ToolWait &tw, const g4::ToolCall &call, const std::atomic<bool> &interrupted, double timeout_s) {
    Json ev = J();
    put(ev, "type", S("tool_call")); put(ev, "id", S(call.id)); put(ev, "name", S(call.name)); put(ev, "arguments", call.arguments);
    { std::lock_guard<std::mutex> l(tw.m); tw.waiting.insert(call.id); }   // before the event: an answer may come at once
    c.send(ev);
    std::unique_lock<std::mutex> l(tw.m);
    // the call ends here whatever its outcome: a later answer to it is refused, not kept
    auto end = [&](std::string r) { tw.waiting.erase(call.id); tw.results.erase(call.id); return r; };
    auto end_unanswered = [&](std::string r) { tw.end_unanswered(call.id); return end(std::move(r)); };
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds((int64_t)(std::min(timeout_s, 1e9) * 1000));   // the clock's nanoseconds overflow past 9.2e9 s
    for (;;) {
        auto it = tw.results.find(call.id);
        if (it != tw.results.end()) return end(it->second);
        if (interrupted) return end_unanswered("{\"error\": \"not_run\", \"message\": \"the call ended before its result came: the user asked something new\"}");
        if (std::chrono::steady_clock::now() >= until) {
            char b[64]; snprintf(b, sizeof b, "%g", timeout_s);
            return end_unanswered(std::string("{\"error\": \"tool_timeout\", \"message\": \"the tool did not return within ") + b + " s\"}");
        }
        tw.cv.wait_for(l, std::chrono::milliseconds(20));
    }
}

Json turn_json(const TurnStats &t) {
    Json o = J();
    put(o, "type", S("turn")); put(o, "turn", N(t.turn, true)); put(o, "transcript", S(t.transcript)); put(o, "reply", S(t.reply));
    put(o, "heard", S(t.heard)); put(o, "interrupted", B(t.interrupted)); put(o, "stop", S(t.stop));
    Json ms = J();
    put(ms, "stt", N(t.stt_ms)); put(ms, "first_text", N(t.first_text_ms)); put(ms, "first_sentence", N(t.first_sentence_ms));
    put(ms, "tts_first", N(t.tts_first_ms)); put(ms, "audible", N(t.audible_ms)); put(ms, "done", N(t.done_ms));
    put(o, "ms_from_release", ms);
    put(o, "audio_s", N(t.audio_s)); put(o, "partials", N(t.partials, true)); put(o, "spec_tokens", N(t.spec_tokens, true));
    put(o, "incremental_words", N(t.incremental_words, true)); put(o, "silence_trimmed_ms", N(t.silence_trimmed_ms)); put(o, "tool_calls", N(t.n_tool_calls, true));
    put(o, "underruns", N(t.underruns, true));
    put(o, "speech_end_ms", N(t.speech_end_ms));   // hands-free: the silence before the release (-1 otherwise)
    return o;
}

// request: the type of the message that failed ("" for an error of the running pipeline)
void send_error(Conn &c, const std::string &m, const std::string &request = "") {
    Json e = J();
    put(e, "type", S("error")); put(e, "message", S(m));
    if (!request.empty()) put(e, "request", S(request));
    c.send(e);
}
}  // namespace

int serve_main(const std::string &socket_path) {
    signal(SIGPIPE, SIG_IGN);   // a client that went away must not end the daemon mid-write
    int ls = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (ls < 0) throw std::runtime_error(std::string("socket: ") + strerror(errno));
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof addr.sun_path) throw std::runtime_error("socket path too long");
    strcpy(addr.sun_path, socket_path.c_str());
    // a socket left by an earlier daemon is replaced; any other file at the path is not removed
    struct stat st;
    if (lstat(socket_path.c_str(), &st) == 0) {
        if (!S_ISSOCK(st.st_mode)) {
            close(ls);
            throw std::runtime_error("cannot listen on " + socket_path + ": a file that is not a socket is there (it is not removed)");
        }
        unlink(socket_path.c_str());
    } else if (errno != ENOENT) {
        const int e = errno;
        close(ls);
        throw std::runtime_error("cannot listen on " + socket_path + ": " + strerror(e));
    }
    // the socket file is the owner's alone (0600): whoever can connect controls the microphone
    const mode_t old_mask = umask(0177);
    const int bound = bind(ls, (sockaddr *)&addr, sizeof addr);
    umask(old_mask);
    if (bound < 0 || listen(ls, 1) < 0) throw std::runtime_error("cannot listen on " + socket_path + ": " + strerror(errno));
    fprintf(stderr, "pi5peak: listening on %s\n", socket_path.c_str());
    Conn c;
    for (;;) {
        c.fd = accept4(ls, nullptr, nullptr, SOCK_CLOEXEC);
        if (c.fd >= 0) break;
        if (errno == EINTR) continue;
        const int e = errno;
        close(ls);
        unlink(socket_path.c_str());
        throw std::runtime_error(std::string("accept: ") + strerror(e));
    }
    const timeval limit{Conn::kSendLimitS, 0};
    setsockopt(c.fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof limit);
    // one connection: a second client is refused at once instead of waiting in the backlog
    close(ls);
    unlink(socket_path.c_str());
    // the devices call into the pipeline once it exists (they open first, so that a device that
    // fails costs no model load)
    std::atomic<Pipeline *> target{nullptr};
    ToolWait tw;   // before p, whose thread uses them until it is joined
    double tool_timeout = 60;
    std::unique_ptr<Sink> sink;
    std::unique_ptr<Pipeline> p;
    std::unique_ptr<AlsaSource> cap;
    std::unique_ptr<Button> btn;
    bool quit = false;
    std::string buf;
    char rb[65536];
    // the pipeline thread stops first: a tool call it runs reads target, which must not be null
    // then; the devices may still call into the stopped pipeline until they are closed
    auto teardown = [&] { if (p) p->shutdown(); target = nullptr; btn.reset(); cap.reset(); p.reset(); sink.reset(); };
    auto device_error = [&c](const std::string &m) { send_error(c, m); };
    auto configure = [&](const Json &m) {
        const Keys k{m, "config"};
        k.only({"type", "stt_model", "llm_model", "tts_models", "voice", "language", "tts_normalize", "system_prompt", "max_reply_tokens",
                "cut_mark", "partial_ms", "partial_gap_ms", "speculate", "incremental_words", "start_lead_tokens", "trim_leading_silence", "preroll_ms", "mlock", "tools",
                "mode", "vad_end_ms", "vad_unchanged_ms", "vad_start_ms", "vad_tail_ms", "wake_word", "nice", "tts_rt_priority",
                "tool_policy", "max_calls", "tool_timeout_s", "playback", "capture", "button"});
        Config cfg;
        cfg.stt_model = k.str("stt_model", cfg.stt_model);
        cfg.llm_model = k.str("llm_model", cfg.llm_model);
        cfg.tts_models = k.str("tts_models", cfg.tts_models);
        cfg.voice = k.str("voice", cfg.voice);
        cfg.language = k.str("language", cfg.language);
        cfg.tts_normalize = k.str("tts_normalize", cfg.tts_normalize);
        cfg.system_prompt = k.str("system_prompt", "");
        cfg.max_reply_tokens = k.integer("max_reply_tokens", cfg.max_reply_tokens);
        cfg.cut_mark = k.str("cut_mark", cfg.cut_mark);
        cfg.partial_ms = k.integer("partial_ms", cfg.partial_ms);
        cfg.partial_gap_ms = k.integer("partial_gap_ms", cfg.partial_gap_ms);
        cfg.speculate = k.flag("speculate", cfg.speculate);
        cfg.incremental_words = k.integer("incremental_words", cfg.incremental_words);
        cfg.start_lead_tokens = k.integer("start_lead_tokens", cfg.start_lead_tokens);
        cfg.trim_leading_silence = k.flag("trim_leading_silence", cfg.trim_leading_silence);
        cfg.preroll_ms = k.integer("preroll_ms", cfg.preroll_ms);
        cfg.mode = k.str("mode", cfg.mode);
        cfg.vad_end_ms = k.integer("vad_end_ms", cfg.vad_end_ms);
        cfg.vad_unchanged_ms = k.integer("vad_unchanged_ms", cfg.vad_unchanged_ms);
        cfg.vad_start_ms = k.integer("vad_start_ms", cfg.vad_start_ms);
        cfg.vad_tail_ms = k.integer("vad_tail_ms", cfg.vad_tail_ms);
        cfg.wake_word = k.str("wake_word", cfg.wake_word);
        cfg.nice = k.integer("nice", cfg.nice);
        cfg.tts_rt_priority = k.integer("tts_rt_priority", cfg.tts_rt_priority);
        cfg.mlock = k.flag("mlock", cfg.mlock);
        cfg.tools = k.tools("tools");
        const std::string pol = k.str("tool_policy", "refuse");
        cfg.tool_options.policy = pol == "refuse" ? g4::ToolPolicy::Refuse : pol == "withhold" ? g4::ToolPolicy::Withhold
                                : pol == "yield" ? g4::ToolPolicy::Yield : pol == "registry" ? g4::ToolPolicy::Registry
                                : throw std::runtime_error("config: tool_policy must be refuse, withhold, yield or registry, not \"" + pol + "\"");
        cfg.tool_options.max_calls = k.integer("max_calls", 10);
        tool_timeout = k.positive("tool_timeout_s", 60.0);
        std::optional<PlaybackConfig> pc;
        if (const Json *v = k.object("playback")) {
            const Keys b{*v, "config", "playback."};
            b.only({"device", "channels", "period_ms", "periods"});
            pc.emplace();
            pc->device = b.str("device", pc->device); pc->channels = b.integer("channels", pc->channels, 1, 64);
            pc->period_ms = b.integer("period_ms", pc->period_ms, 1, 1000); pc->periods = b.integer("periods", pc->periods, 1, 64);
        }
        std::optional<CaptureConfig> cc;
        if (const Json *v = k.object("capture")) {
            const Keys b{*v, "config", "capture."};
            b.only({"device", "channels", "speech_channel", "period_ms"});
            cc.emplace();
            cc->device = b.str("device", cc->device); cc->channels = b.integer("channels", cc->channels, 1, 64);
            cc->speech_channel = b.integer("speech_channel", cc->speech_channel, 0, 63); cc->period_ms = b.integer("period_ms", cc->period_ms, 1, 1000);
            if (cc->speech_channel >= cc->channels)   // here, not when the device opens: before any opens
                b.bad("speech_channel", "below channels (" + std::to_string(cc->channels) + "), not " + std::to_string(cc->speech_channel));
        }
        std::optional<ButtonConfig> bc;
        if (const Json *v = k.object("button")) {
            const Keys b{*v, "config", "button."};
            b.only({"chip", "line", "active_low", "bias", "debounce_ms"});
            bc.emplace();
            bc->chip = b.str("chip", bc->chip); bc->line = b.integer("line", bc->line, 0, 1023);
            bc->active_low = b.flag("active_low", bc->active_low); bc->bias = b.str("bias", bc->bias);
            bc->debounce_ms = b.integer("debounce_ms", bc->debounce_ms, 0, 10000);
            if (bc->bias != "pull-up" && bc->bias != "pull-down" && bc->bias != "disabled" && bc->bias != "as-is")
                b.bad("bias", "pull-up, pull-down, disabled or as-is, not \"" + bc->bias + "\"");
        }
        check_config(cfg);   // a bad value is refused before a device opens or a model loads
        // before the devices' threads start (they inherit it; the Pipeline sets it again for its own)
        if (cfg.nice != 0) set_nice(cfg.nice);
        auto runner = [&c, &tw, &target, tool_timeout](const g4::ToolCall &call) {
            return wait_result(c, tw, call, target.load()->interrupted(), tool_timeout);   // the pipeline thread: it exists
        };
        if (cfg.tool_options.policy == g4::ToolPolicy::Registry) cfg.tool_options.runner = runner;
        cfg.yield_handler = runner;
        // devices
        if (pc) {
            sink = std::make_unique<AlsaSink>(*pc, device_error);
        } else {
            sink = std::make_unique<SocketSink>([&c](const float *x, int n) {
                std::vector<int16_t> s(n);
                for (int i = 0; i < n; i++) s[i] = (int16_t)std::lrint(std::max(-1.f, std::min(1.f, x[i])) * 32767.f);
                Json e = J(); put(e, "type", S("audio_out")); put(e, "rate", N(Sink::kRate, true));
                put(e, "pcm", S(b64((const uint8_t *)s.data(), s.size() * 2)));
                c.send(e);
            });
        }
        if (cc) cap = std::make_unique<AlsaSource>(*cc, [&target](const float *x, int n) { if (Pipeline *P = target.load()) P->audio(x, n); },
                                                   [&target, device_error](const std::string &m) { device_error(m); if (Pipeline *P = target.load()) P->capture_failed(); });
        if (bc) {
            btn = std::make_unique<Button>(*bc, [&target, &c](bool down) {
                Pipeline *P = target.load();
                if (!P) return;   // still loading
                if (down) P->press(); else P->release();
                Json e = J(); put(e, "type", S(down ? "press" : "release")); put(e, "source", S("button")); c.send(e);
            }, device_error);
        }
        p = std::make_unique<Pipeline>(cfg, *sink);
        p->on_partial = [&c](const std::string &t) { Json e = J(); put(e, "type", S("partial")); put(e, "text", S(t)); c.send(e); };
        p->on_final = [&c](const std::string &t) { Json e = J(); put(e, "type", S("final")); put(e, "text", S(t)); c.send(e); };
        p->on_sentence = [&c](const std::string &t) { Json e = J(); put(e, "type", S("sentence")); put(e, "text", S(t)); c.send(e); };
        p->on_turn = [&c](const TurnStats &t) { c.send(turn_json(t)); };
        p->on_error = [&c](const std::string &t) { send_error(c, t); };
        p->on_vad = [&c](bool began) { Json e = J(); put(e, "type", S(began ? "press" : "release")); put(e, "source", S("vad")); c.send(e); };
        p->on_voice = [&c](const std::string &v, const std::string &lang) {
            Json e = J(); put(e, "type", S("voice")); put(e, "voice", S(v)); put(e, "language", S(lang)); c.send(e);
        };
        target = p.get();
        p->start();
        Json r = J(); put(r, "type", S("ready")); put(r, "load_ms", N(p->load_ms));
        c.send(r);
    };
    auto handle = [&](const Json &m, const std::string &type) {
        if (type == "config") {
            if (p) throw std::runtime_error("config: already configured (one config per connection)");
            // a config that fails leaves nothing behind: a corrected one may follow
            try { configure(m); } catch (...) { teardown(); throw; }
            return;
        }
        if (type == "shutdown") { quit = true; return; }   // never refused (its keys are not checked)
        if (!p) throw std::runtime_error((type.empty() ? std::string("a message without a type") : type) + ": send a config first");
        const Keys k{m, type};
        if (type == "press") { k.only({"type"}); p->press(); }
        else if (type == "release") { k.only({"type"}); p->release(); }
        else if (type == "audio") {
            k.only({"type", "pcm"});
            auto raw = unb64(k.str("pcm", ""));
            std::vector<float> x(raw.size() / 2);
            for (size_t i = 0; i < x.size(); i++) x[i] = (int16_t)(raw[2 * i] | raw[2 * i + 1] << 8) / 32768.f;
            p->audio(x.data(), (int)x.size());
        } else if (type == "inject") { k.only({"type", "text"}); p->inject(k.str("text", "")); }
        else if (type == "mode") {
            k.only({"type", "mode"});
            p->set_mode(k.str("mode", ""));
            Json e = J(); put(e, "type", S("mode")); put(e, "mode", S(p->hands_free() ? "vad" : "push_to_talk")); c.send(e);
        }
        else if (type == "wake_word") {
            k.only({"type", "wake_word"});
            const std::string w = k.str("wake_word", "");
            p->set_wake_word(w);
            Json e = J(); put(e, "type", S("wake_word")); put(e, "wake_word", S(w)); c.send(e);
        }
        else if (type == "voice") { k.only({"type", "voice", "language"}); p->set_voice(k.str("voice", ""), k.str("language", "")); }
        else if (type == "begin") {
            k.only({"type", "system_prompt", "tools"});
            p->begin(k.str("system_prompt", ""), k.tools("tools"));
        } else if (type == "tool_result") {
            k.only({"type", "id", "result"});
            const std::string id = k.str("id", "");
            const Json *res = m.find("result");
            if (!res) throw std::runtime_error("tool_result: missing result");
            std::lock_guard<std::mutex> l(tw.m);
            // a result for a call that ended without it (a press, tool_timeout) is dropped quietly
            if (tw.answer(id, res->kind == Json::Str ? res->str : res->dump()) == ToolWait::Answer::Refused)
                throw std::runtime_error("tool_result: no call \"" + id + "\" waits for a result (an unknown id, or a call that was "
                                         "answered already); this result is dropped");
        } else throw std::runtime_error("unknown message type \"" + type + "\"");
    };
    for (;;) {
        ssize_t r = ::read(c.fd, rb, sizeof rb);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; break; }   // the client closed: the daemon ends
        buf.append(rb, (size_t)r);
        size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos) {
            std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            std::string type;
            try {
                const Json m = Json::parse(line);
                type = Keys{m, "message"}.str("type", "");
                handle(m, type);
            } catch (const std::exception &e) {
                send_error(c, e.what(), type);
            }
            if (quit) break;
        }
        if (quit) break;
    }
    teardown();
    close(c.fd);
    return 0;
}

}  // namespace vp
