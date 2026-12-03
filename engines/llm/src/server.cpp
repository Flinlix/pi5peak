// g4 serve: the LLM stage of a voice pipeline (STT -> LLM -> TTS) as a socket server.
// Protocol: one JSON object per line, both directions.
//   client -> engine
//     {"type":"system","text":"..."}       start a conversation (system prompt; "" for none)
//     {"type":"partial","text":"..."}      STT partial transcript of the current utterance
//     {"type":"final","text":"..."}        final transcript: reply to it
//     {"type":"interrupt","spoken":"..."}  barge-in: stop the reply; keep only what was spoken
//                                          (omit "spoken" to keep all that was generated)
//     {"type":"reset"}                     same conversation start again (system prompt kept)
//   engine -> client
//     {"type":"ready","startup_ms":..}     after a system message (and once on connect)
//     {"type":"token","text":".."}         each piece of reply text as soon as it is known
//     {"type":"sentence","text":".."}      text ready to be spoken: up to a sentence end
//     {"type":"done","stop":"..","ttft_ms":..,"ttfs_ms":..,"total_ms":..,"tokens":..,"spec_tokens":..}
//     {"type":"error","message":".."}
// A line that is not a JSON object (an HTTP request from a browser, for one) is not this
// protocol: the connection is closed, and so it is after 1 MiB without a newline. A malformed
// JSON object gets an error and reading goes on.
// While idle the engine decodes ahead of the next question and, with eager speculation,
// answers the newest partial transcript into a buffer. A final with the same text uses it; a
// buffer for another text becomes drafts for the new reply.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include "common/json.h"
#include "g4/session.h"

namespace g4 {

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string json_escape(const std::string &s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o;
}

struct Cmd { std::string type, text; bool has_spoken = false; uint64_t seq = 0; };

// Splits streamed text into speakable sentences. A sentence ends at . ! ? (followed by a
// space, a newline, or the end) or at a newline, after some letters or digits. A '.' right
// after a digit waits for the next piece, so "3.5" is not cut.
class Sentencer {
public:
    // returns complete sentences found after adding piece
    std::vector<std::string> add(const std::string &piece) {
        std::vector<std::string> out;
        buf_ += piece;
        size_t start = 0;
        for (size_t i = scan_; i < buf_.size(); i++) {
            unsigned char c = (unsigned char)buf_[i];
            if (std::isalnum(c) || c >= 0x80) { content_ = true; continue; }
            bool end = false;
            if (c == '\n') end = content_;
            else if ((c == '.' || c == '!' || c == '?') && content_) {
                if (i + 1 >= buf_.size()) {
                    // a '.' right after a digit may be a decimal point: wait for the next piece
                    if (c == '.' && i > 0 && std::isdigit((unsigned char)buf_[i - 1])) { scan_ = i; return flush_until(start, out); }
                    end = true;
                } else {
                    unsigned char n = (unsigned char)buf_[i + 1];
                    end = c != '.' || !(std::isalnum(n) || n >= 0x80);  // "3.5", "e.g", "x.com" go on
                }
            }
            if (end) {
                size_t e = i + 1;
                while (e < buf_.size() && (buf_[e] == '"' || buf_[e] == ')' || buf_[e] == '!' || buf_[e] == '?' || buf_[e] == '.')) e++;
                std::string sent = buf_.substr(start, e - start);
                if (sent.find_first_not_of(" \n\t") != std::string::npos) out.push_back(trim(sent));
                start = e;
                i = e - 1;
                content_ = false;
            }
        }
        scan_ = buf_.size();
        return flush_until(start, out);
    }
    std::string rest() {
        std::string r = trim(buf_);
        buf_.clear(); scan_ = 0; content_ = false;
        return r;
    }

private:
    std::vector<std::string> &flush_until(size_t start, std::vector<std::string> &out) {
        buf_.erase(0, start);
        scan_ = scan_ >= start ? scan_ - start : 0;
        return out;
    }
    static std::string trim(const std::string &s) {
        size_t a = s.find_first_not_of(" \t\n"), b = s.find_last_not_of(" \t\n");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }
    std::string buf_;
    size_t scan_ = 0;
    bool content_ = false;
};

class Server {
public:
    Server(Session &s, bool eager, int spec_budget) : s_(s), eager_(eager), spec_budget_(spec_budget) {}

    void serve_fd(int fd) {
        fd_ = fd;
        stop_ = false;
        q_.clear();
        spec_text_.clear();
        cancel_.store(false);
        // drops a speculative reply left by the previous client; after a failed system message
        // there is no conversation, and the next system message starts one
        try { s_.user_partial(""); } catch (const std::exception &) {}
        std::thread reader([this] { read_loop(); });
        send("{\"type\":\"ready\",\"startup_ms\":" + std::to_string((int)startup_ms) + "}");
        engine_loop();
        reader.join();
        fd_ = -1;
    }
    double startup_ms = 0;
    std::string system_prompt;

private:
    void send(const std::string &line) {
        std::lock_guard<std::mutex> lk(wmu_);
        if (fd_ < 0) return;
        std::string l = line + "\n";
        const char *p = l.data(); size_t n = l.size();
        while (n > 0) {
            ssize_t w = ::send(fd_, p, n, MSG_NOSIGNAL);
            if (w <= 0) return;
            p += w; n -= w;
        }
    }
    // far above any message (a system prompt fills the context at a few tens of KB); a client
    // that never sends a newline would otherwise grow the buffer until the OOM killer acts,
    // next to the locked weights
    static constexpr size_t kMaxLine = 1 << 20;
    void read_loop() {
        std::string buf;
        char tmp[4096];
        for (bool open = true; open;) {
            ssize_t r = ::read(fd_, tmp, sizeof tmp);
            if (r <= 0) break;
            buf.append(tmp, r);
            size_t nl;
            while (open && (nl = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                const size_t first = line.find_first_not_of(" \r\t");
                if (first == std::string::npos) continue;
                if (line[first] != '{') {
                    // not this protocol (an HTTP request line, for one): a browser page must not
                    // be able to smuggle messages in a request body
                    send("{\"type\":\"error\",\"message\":\"bad message: not a JSON object; closing\"}");
                    open = false;
                    break;
                }
                Cmd c;
                try {
                    const common::Json j = common::Json::parse(line);
                    const common::Json *type = j.find("type");
                    if (!type || type->kind != common::Json::Str) { send("{\"type\":\"error\",\"message\":\"bad message: no type\"}"); continue; }
                    c.type = type->str;
                    if (const common::Json *t = j.find("text"); t && t->kind == common::Json::Str) c.text = t->str;
                    if (const common::Json *sp = j.find("spoken"); sp && sp->kind == common::Json::Str) { c.text = sp->str; c.has_spoken = true; }
                } catch (const std::exception &e) {
                    send("{\"type\":\"error\",\"message\":\"bad message: " + json_escape(e.what()) + "\"}");
                    continue;
                }
                std::lock_guard<std::mutex> lk(mu_);
                c.seq = ++seq_;
                if (c.type == "interrupt" || c.type == "system" || c.type == "reset") {
                    cancel_seq_ = c.seq;
                    cancel_.store(true);  // stop a running reply now
                }
                q_.push_back(c);
                idle_cancel_.store(true);  // idle work (decode ahead) yields to any message
                cv_.notify_one();
            }
            if (open && buf.size() > kMaxLine) {
                send("{\"type\":\"error\",\"message\":\"bad message: a line longer than " + std::to_string(kMaxLine) + " bytes; closing\"}");
                open = false;
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        cancel_.store(true);
        cv_.notify_one();
    }
    bool queue_nonempty() { std::lock_guard<std::mutex> lk(mu_); return !q_.empty() || stop_; }

    void engine_loop() {
        for (;;) {
            Cmd c;
            {
                std::unique_lock<std::mutex> lk(mu_);
                // idle work first: decode ahead, then speculation on the newest partial
                while (q_.empty() && !stop_) {
                    idle_cancel_.store(false);  // under the lock: a message pushed later sets it again
                    lk.unlock();
                    bool worked = false;
                    try {
                    worked = s_.idle_work(&idle_cancel_);
                    if (!worked && eager_ && !spec_text_.empty() && !s_.speculation_finished() && !(s_.speculating() && s_.speculated_tokens() >= spec_budget_)) {
                        s_.speculate(spec_text_, spec_budget_, [this] { return queue_nonempty(); });
                        worked = s_.speculating() && !s_.speculation_finished() && s_.speculated_tokens() < spec_budget_;
                    }
                    } catch (const std::exception &e) {
                        spec_text_.clear();
                        worked = false;
                        send("{\"type\":\"error\",\"message\":\"" + json_escape(e.what()) + "\"}");
                    }
                    lk.lock();
                    if (!worked && q_.empty() && !stop_) cv_.wait(lk);
                }
                if (stop_) return;  // client gone: drop what it queued
                c = q_.front();
                q_.pop_front();
            }
            try {
                handle(c);
            } catch (const std::exception &e) {
                send("{\"type\":\"error\",\"message\":\"" + json_escape(e.what()) + "\"}");
            }
        }
    }

    // a reply is cancelled by any cancelling command that came after it, and by the client's end
    void arm_cancel(const Cmd &c) {
        std::lock_guard<std::mutex> lk(mu_);
        cancel_.store(stop_ || cancel_seq_ > c.seq);
    }
    void handle(const Cmd &c) {
        if (c.type == "system" || c.type == "reset") {
            arm_cancel(c);
            if (c.type == "system") system_prompt = c.text;
            double t0 = now_ms();
            s_.begin(system_prompt);
            spec_text_.clear();
            send("{\"type\":\"ready\",\"startup_ms\":" + std::to_string((int)(now_ms() - t0)) + "}");
        } else if (c.type == "partial") {
            s_.user_partial(c.text);
            spec_text_ = c.text;
        } else if (c.type == "final") {
            arm_cancel(c);
            spec_text_.clear();
            Sentencer sen;
            ReplyStats st;
            try {
                st = s_.reply(c.text, [&](const std::string &piece) {
                    send("{\"type\":\"token\",\"text\":\"" + json_escape(piece) + "\"}");
                    for (auto &snt : sen.add(piece)) send("{\"type\":\"sentence\",\"text\":\"" + json_escape(snt) + "\"}");
                }, &cancel_);
            } catch (const std::exception &e) {
                send("{\"type\":\"error\",\"message\":\"" + json_escape(e.what()) + "\"}");
                send("{\"type\":\"done\",\"stop\":\"error\"}");
                return;
            }
            std::string rest = sen.rest();
            if (!rest.empty() && st.stop != StopReason::Interrupted) send("{\"type\":\"sentence\",\"text\":\"" + json_escape(rest) + "\"}");
            const char *stop = st.stop == StopReason::EndOfTurn ? "end_of_turn" : st.stop == StopReason::TokenLimit ? "token_limit"
                             : st.stop == StopReason::Interrupted ? "interrupted" : "context_full";
            char b[256];
            snprintf(b, sizeof b, "{\"type\":\"done\",\"stop\":\"%s\",\"ttft_ms\":%.1f,\"ttfs_ms\":%.1f,\"total_ms\":%.1f,\"tokens\":%d,\"spec_tokens\":%d}",
                     stop, st.t_first_text_ms, st.t_first_sentence_ms, st.t_total_ms, st.n_generated, st.n_spec_tokens);
            send(b);
        } else if (c.type == "interrupt") {
            arm_cancel(c);
            if (c.has_spoken) s_.truncate_last_reply(c.text);
        } else {
            send("{\"type\":\"error\",\"message\":\"unknown type " + json_escape(c.type) + "\"}");
        }
    }

    Session &s_;
    bool eager_;
    int spec_budget_;
    int fd_ = -1;
    std::mutex mu_, wmu_;
    std::condition_variable cv_;
    std::deque<Cmd> q_;
    bool stop_ = false;
    std::atomic<bool> cancel_{false};
    std::atomic<bool> idle_cancel_{false};
    uint64_t seq_ = 0, cancel_seq_ = 0;
    std::string spec_text_;
};
}  // namespace

int serve_main(Session &s, const std::string &listen, const std::string &system_prompt, bool eager, int spec_budget, double startup_ms) {
    signal(SIGPIPE, SIG_IGN);
    int lfd;
    if (listen.rfind("unix:", 0) == 0) {
        std::string path = listen.substr(5);
        sockaddr_un a{}; a.sun_family = AF_UNIX;
        if (path.size() >= sizeof a.sun_path) {   // cut, it would be another file's
            fprintf(stderr, "g4: --listen %s: the path is longer than %zu bytes\n", listen.c_str(), sizeof a.sun_path - 1);
            return 1;
        }
        lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        strncpy(a.sun_path, path.c_str(), sizeof(a.sun_path) - 1);
        // a socket left by an earlier server is replaced; any other file at the path is not removed
        struct stat st;
        if (lstat(path.c_str(), &st) == 0) {
            if (!S_ISSOCK(st.st_mode)) {
                fprintf(stderr, "cannot listen on %s: a file that is not a socket is there (it is not removed)\n", path.c_str());
                return 1;
            }
            unlink(path.c_str());
        }
        if (bind(lfd, (sockaddr *)&a, sizeof a) != 0) { perror("bind"); return 1; }
    } else {
        int port = std::stoi(listen.substr(listen.rfind(':') + 1));
        std::string host = listen.find(':') != std::string::npos ? listen.substr(0, listen.rfind(':')) : "127.0.0.1";
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port);
        // an address that does not parse would leave 0.0.0.0, every interface: refuse it
        if (port < 1 || port > 65535 || inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) {
            fprintf(stderr, "g4: --listen %s: want IPV4:PORT (for example 127.0.0.1:8765) or unix:PATH\n", listen.c_str());
            return 1;
        }
        lfd = socket(AF_INET, SOCK_STREAM, 0);
        int one = 1; setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(lfd, (sockaddr *)&a, sizeof a) != 0) { perror("bind"); return 1; }
    }
    if (::listen(lfd, 4) != 0) { perror("listen"); return 1; }
    Server srv(s, eager, spec_budget);
    srv.startup_ms = startup_ms;
    srv.system_prompt = system_prompt;
    fprintf(stderr, "g4: ready after %.0f ms, listening on %s (eager %s)\n", startup_ms, listen.c_str(), eager ? "on" : "off");
    for (;;) {
        int fd = accept(lfd, nullptr, nullptr);
        if (fd < 0) continue;
        int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        srv.serve_fd(fd);
        close(fd);
    }
}

}  // namespace g4
