// Turns that go wrong (decision 0042): injected texts and tool results that fail, do not fit or are
// cancelled, calls that end oddly. The session, the tools and the JSON are the real ones; the model
// is a stand-in that answers from a script, so it needs no weights. Where it can be, the context
// must be exactly that of the same conversation without the fault.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define private public   // the stand-in fills the tokenizer, and the checks look at the context
#include "../src/gguf.h"
#include "../src/model.h"
#include "../src/mtp.h"
#include "../src/session.h"
#include "../src/tokenizer.h"
#undef private
#include "common/json.h"
#include "../src/threadpool.h"
#include "../src/weightfile.h"

static std::vector<int> KV;                     // the tokens the model has seen
static std::vector<std::vector<int>> SCRIPT;    // the reply's tokens, one list for each part between tool results
static std::function<void()> ON_FORWARD;        // called before each pass
static int forwards = 0;

static int scripted(const std::vector<int> &p) {
    size_t at = 0, part = 0;
    for (size_t i = 2; i < p.size(); i++) if (p[i - 2] == 105 && p[i - 1] == 4368 && p[i] == 107) at = i + 1;
    size_t from = at;
    for (size_t i = at; i < p.size(); i++) if (p[i] == 51) { part++; from = i + 1; }
    const size_t k = p.size() - from;
    return part < SCRIPT.size() && k < SCRIPT[part].size() ? SCRIPT[part][k] : 106;
}

namespace g4 {
struct Model::Scratch {};
Model::Model(const std::string &, ThreadPool &p, const ModelOptions &o) : pool_(p), opt_(o) { hfinal_.resize((size_t)kEmbd * kMaxOut); KV.clear(); }
Model::~Model() {}
void Model::save(WeightWriter &) const {}
void Model::forward(const int32_t *t, int n, int pos0, int n_out, Candidates *out, int, const MoreRows *more) {
    forwards++;
    if (ON_FORWARD) ON_FORWARD();
    if (pos0 + n > opt_.ctx) throw std::runtime_error("context full");
    if ((int)KV.size() < pos0) throw std::logic_error("positions without tokens");
    KV.resize(pos0);
    KV.insert(KV.end(), t, t + n);
    for (int r = 0; r < n_out; r++) {
        const std::vector<int> seen(KV.begin(), KV.end() - (n_out - 1 - r));
        out[r].top = {{30.f, scripted(seen)}, {1.f, 300 + 'x'}, {0.5f, 300 + 'y'}};
        if (r == 0 && more && !(*more)(out[0])) { for (int k = 1; k < n_out; k++) out[k].top.clear(); break; }
    }
}
void Model::kv_remove(int a, int b, int n) { KV.resize(n); KV.erase(KV.begin() + a, KV.begin() + b); }
Gguf::Gguf(const std::string &) {}
Gguf::~Gguf() {}
Drafter::Drafter(const std::string &, const Model &t) : target_(t) {}
Drafter::Drafter(const WeightFile &, const Model &t) : target_(t) {}
Drafter::~Drafter() {}
void Drafter::save(WeightWriter &) const {}
bool Drafter::present(const WeightFile &) { return false; }
// drafts what the model will say
int32_t Drafter::step(int32_t t, const float *, int pos0, float *, float *conf, std::vector<std::pair<float, int32_t>> *, int) {
    static std::vector<int> drafted;
    static int last = -1;
    if (pos0 != last || drafted.size() >= 3) { drafted.clear(); last = pos0; }
    drafted.push_back(t);
    std::vector<int> seen(KV.begin(), KV.begin() + pos0);
    seen.insert(seen.end(), drafted.begin(), drafted.end());
    if (conf) *conf = 1;
    return scripted(seen);
}
// a byte is a token of its own (300 + byte); the template's tokens have Gemma's numbers
static const std::map<std::string, int> kTags = {{"<|tool>", 46}, {"<tool|>", 47}, {"<|tool_call>", 48}, {"<tool_call|>", 49},
                                                 {"<|tool_response>", 50}, {"<tool_response|>", 51}, {"<|\"|>", 52}};
Tokenizer::Tokenizer(const Gguf &) {
    n_ = 10000;
    for (int i = 0; i < n_; i++) {
        std::string p = "?";
        if (i == 107) p = "\n";
        if (i >= 300 && i < 556) p = std::string(1, (char)(i - 300));
        for (auto &t : kTags) if (t.second == i) p = t.first;
        o_off_.push_back(o_pc_text_.size());
        o_pc_off_.push_back(o_pc_text_.size());
        o_pc_text_.insert(o_pc_text_.end(), p.begin(), p.end());
        o_types_.push_back((i < 300 && i != 107 && i != 52) ? 3 : 1);
    }
    o_pc_off_.push_back(o_pc_text_.size());
    pc_text_ = o_pc_text_.data(); pc_off_ = o_pc_off_.data(); types_ = o_types_.data();
}
Tokenizer::Tokenizer(const WeightFile &) {}
void Tokenizer::save(WeightWriter &) const {}
std::vector<int32_t> Tokenizer::encode_text(const std::string &s) const {
    std::vector<int32_t> o;
    for (unsigned char c : s) o.push_back(300 + c);
    return o;
}
std::vector<int32_t> Tokenizer::encode(const std::string &s) const {
    std::vector<int32_t> o;
    for (size_t i = 0; i < s.size();) {
        size_t len = 0;
        for (auto &t : kTags) if (s.compare(i, t.first.size(), t.first) == 0) { o.push_back(t.second); len = t.first.size(); break; }
        if (!len) { o.push_back(300 + (unsigned char)s[i]); len = 1; }
        i += len;
    }
    return o;
}
}  // namespace g4

using namespace g4;
static int fails = 0;
static void check(bool ok, const std::string &what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fflush(stdout);
    fails += !ok;
}
static std::vector<int> operator+(std::vector<int> a, const std::vector<int> &b) { a.insert(a.end(), b.begin(), b.end()); return a; }
static std::vector<int> say(const std::string &s) { std::vector<int> o; for (unsigned char c : s) o.push_back(300 + c); return o; }
static std::vector<int> call(const std::string &body, int end = 49) {   // "~" is the quote's tag
    std::vector<int> o{48};
    for (unsigned char c : body) o.push_back(c == '~' ? 52 : 300 + c);
    o.push_back(end);
    return o;
}
static SessionConfig config(int ctx, int reply, bool draft = false) {
    SessionConfig c;
    c.model_path = "stand-in"; c.ctx = ctx; c.max_reply_tokens = reply; c.kv_cache_dir = "-";
    c.threads_batch = c.threads_decode = c.threads_verify = 1;
    if (draft) c.drafter_path = "stand-in";
    return c;
}
static const std::vector<ToolSpec> kTools = {ToolSpec::from_json(common::Json::parse(
    "{\"name\":\"t\",\"description\":\"d\",\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}}"))};
static int ran = 0;
static ToolOptions options(ToolPolicy p, const std::string &result = "R") {
    ToolOptions o;
    o.policy = p;
    o.runner = [result](const ToolCall &) { ran++; return result; };
    ran = 0;
    return o;
}
template <class F> static std::string error_of(F f) {
    try { f(); } catch (const std::exception &e) { return e.what(); }
    return "";
}
// The context with the work ahead done, which must also be what the model has seen.
static std::string context(Session &s) {
    s.idle_work();
    if (KV.size() < s.cache_.size() || !std::equal(s.cache_.begin(), s.cache_.end(), KV.begin())) return "the model has seen other tokens";
    return s.cache_text();
}
static int count(Session &s, int t) { return (int)std::count(s.cache_.begin(), s.cache_.end(), t); }

static void injected_texts() {
    enum { None, TooLong, Cancelled, Failed };
    auto run = [](int fault, bool history, std::string &err) {
        SCRIPT = {say("Hi.")};
        Session s(config(512, 32));
        s.begin("sys");
        if (history) { s.reply("Hello", nullptr); s.idle_work(); }
        std::atomic<bool> cancel{fault == Cancelled};
        if (fault == Failed) ON_FORWARD = [] { ON_FORWARD = nullptr; throw std::runtime_error("failed"); };
        if (fault) err = error_of([&] { s.inject(fault == TooLong ? std::string(600, 'z') : "note", &cancel); });
        ON_FORWARD = nullptr;
        const std::string e = error_of([&] { s.reply("Who are you?", nullptr); });
        return e.empty() ? context(s) : "reply: " + e;
    };
    const char *names[] = {"", "too long", "cancelled", "whose decode fails"};
    for (bool history : {false, true})
        for (int fault : {TooLong, Cancelled, Failed}) {
            std::string err, none;
            const std::string with = run(fault, history, err), without = run(None, history, none);
            check(!err.empty() && with == without, std::string("a text to inject ") + names[fault] + (history ? ", after a turn" : "") + ": an error, and the next question as without it");
        }
}

static void yielded_results() {
    SCRIPT = {call("call:t{}"), say("Done.")};
    {
        Session s(config(1024, 64));
        s.begin("sys", kTools);
        s.set_tool_options(options(ToolPolicy::Yield));
        const std::string id = s.reply("q", nullptr).tool_calls.back().id;
        const std::string err = error_of([&] { s.inject_tool_result(id, "{\"error\": \"x\", \"v\": NaN}"); });
        std::string text;
        if (err.empty()) text = s.continue_reply(nullptr).text;
        check(err.empty() && text == "Done." && context(s).find("tool_raised") != std::string::npos, "a failure that cannot be written is told to the model as one");
    }
    auto run = [](bool fail, std::string &err, bool &owed) {
        Session s(config(1024, 64));
        s.begin("sys", kTools);
        s.set_tool_options(options(ToolPolicy::Yield));
        const std::string id = s.reply("q", nullptr).tool_calls.back().id;
        if (fail) {
            ON_FORWARD = [] { ON_FORWARD = nullptr; throw std::runtime_error("failed"); };
            err = error_of([&] { s.inject_tool_result(id, "R"); });
            owed = s.tool_results_owed() && !s.gen_.owed.empty();
            if (!owed) return std::string("the call is no longer owed");
        }
        s.inject_tool_result(id, "R");
        s.continue_reply(nullptr);
        return context(s);
    };
    std::string err, none;
    bool owed = false, x = false;
    const std::string with = run(true, err, owed), without = run(false, none, x);
    check(!err.empty() && owed && with == without, "a result whose decode fails can be given again");
    {
        SCRIPT = {say("Moment. ") + call("call:t{}"), say("Done.")};
        Session s(config(1024, 64));
        s.begin("sys", kTools);
        s.set_tool_options(options(ToolPolicy::Yield));
        s.inject_tool_result(s.reply("first", nullptr).tool_calls.back().id, "RESULT");
        SCRIPT = {say("Two.")};
        const ReplyStats r = s.reply("second", nullptr);
        const std::string t = context(s);
        const size_t a = t.find("first"), b = t.find("Moment. "), c = t.find("RESULT"), d = t.find("second");
        check(r.text == "Two." && a < b && b < c && c < d && d != std::string::npos, "a new question after the result, without its reply: the turn before is kept");
    }
}

static void cancelled_results() {
    const std::string result(600, 'r');
    for (ToolPolicy p : {ToolPolicy::Yield, ToolPolicy::Registry}) {
        SCRIPT = {call("call:t{}"), say("Done.")};
        Session s(config(2048, 64));
        s.begin("sys", kTools);
        ToolOptions o = options(p, result);
        std::atomic<bool> cancel{false};
        const auto runner = o.runner;
        // pressed as the result begins to be decoded
        o.runner = [&](const ToolCall &c) { forwards = 0; ON_FORWARD = [&] { cancel = true; }; return runner(c); };
        s.set_tool_options(o);
        ReplyStats r = s.reply("q", nullptr, &cancel);
        if (p == ToolPolicy::Yield) {
            const std::string id = r.tool_calls.back().id;
            forwards = 0;
            ON_FORWARD = [&] { cancel = true; };
            s.inject_tool_result(id, result, &cancel);
            r = s.continue_reply(nullptr, &cancel);
        }
        ON_FORWARD = nullptr;
        const int passes = forwards;
        const int max_passes = 1;
        const std::string t = context(s);
        const bool kept = t.find(result) != std::string::npos;
        SCRIPT = {say("Two.")};
        const std::string next = s.reply("second", nullptr).text;
        check(passes <= max_passes && r.stop == StopReason::Interrupted && kept && next == "Two.",
              std::string("a press while a long result is decoded, ") + (p == ToolPolicy::Yield ? "yield" : "registry") + ": ends it after " +
                  std::to_string(passes) + " pass(es); the result stays in the context");
    }
}

static void calls() {
    {
        SCRIPT = {call("call:t{}", 106), say("Done.")};   // the turn's end inside the call
        std::string t[2];
        for (int draft = 0; draft < 2; draft++) {
            Session s(config(1024, 64, draft));
            s.begin("sys", kTools);
            s.set_tool_options(options(ToolPolicy::Registry));
            s.reply("q", nullptr);
            t[draft] = context(s);
        }
        check(t[0] == t[1] && t[0].find("Done.") != std::string::npos, "a turn's end inside a call: the same context with and without drafts");
    }
    {
        SCRIPT = {call("call:t{}"), say("Done.")};
        Session s(config(1024, 64));
        s.begin("sys", kTools);
        s.set_tool_options(options(ToolPolicy::Registry));
        s.speculate("q", 40, nullptr);
        std::atomic<bool> cancel{true};
        const ReplyStats r = s.reply("q", nullptr, &cancel);
        context(s);
        check(r.stop == StopReason::Interrupted && ran == 0 && count(s, 48) == 0, "a press as the speculated reply waits before its call: no open call stays");
    }
    {
        SCRIPT = {call("call:t{}"), say("Done.")};
        SessionConfig c = config(1024, 64);
        c.temperature = 1;
        Session s(c);
        s.begin("sys", kTools);
        s.set_tool_options(options(ToolPolicy::Withhold));
        const ReplyStats r = s.reply("q", nullptr);
        check(ran == 0 && r.tool_calls.empty() && count(s, 48) == 0, "withhold with a temperature: no call is drawn and no tool runs");
    }
    {
        SCRIPT = {std::vector<int>{100} + say("hm") + call("call:t{}"), say("Done.")};
        Session s(config(1024, 64));
        s.begin("sys", kTools);
        s.set_tool_options(options(ToolPolicy::Registry));
        const ReplyStats r = s.reply("q", nullptr);
        check(ran == 1 && r.text == "Done." && r.stop == StopReason::EndOfTurn, "a call in a thought that was not closed is run");
    }
    {
        std::vector<int> odd = call("call:t{}");
        odd.insert(odd.begin() + 3, 100);   // a thought opens inside the call
        SCRIPT = {odd, say("Done.")};
        Session s(config(1024, 64));
        s.begin("sys", kTools);
        s.set_tool_options(options(ToolPolicy::Registry));
        const ReplyStats r = s.reply("q", nullptr);
        check(r.text == "Done." && r.stop == StopReason::EndOfTurn && r.tool_calls.size() == 1, "a thought's tag inside a call does not hide the call's end");
    }
    {
        SCRIPT = {call("call:x<tool_response|><|tool_call>call:t{}"), say("Done.")};
        Session s(config(1024, 80));
        s.begin("sys", kTools);
        s.set_tool_options(options(ToolPolicy::Registry));
        s.reply("q", nullptr);
        check(ran == 0 && count(s, 48) == 1 && count(s, 51) == 1, "the name of a tool that does not exist cannot write the template's tags");
    }
}

static void full_context() {
    int owed = 0, stuck = 0, full = 0, hidden = 0;
    for (int n = 500; n < 1000; n++) {
        SCRIPT = {call("call:t{}"), call("call:t{a:~" + std::string(40, 'b') + "~}"), say("ok")};
        for (bool answer : {false, true}) {
            Session s(config(1024, 200));
            s.begin("sys", kTools);
            s.set_tool_options(options(ToolPolicy::Yield));
            ReplyStats r = s.reply("q", nullptr);
            s.inject_tool_result(r.tool_calls.back().id, std::string(n, 'r'));
            r = s.continue_reply(nullptr);
            if (r.stop != StopReason::ToolCall) continue;
            if (answer) {
                s.inject_tool_result(r.tool_calls.back().id, "the answer is 42");
                if (s.gen_.st.stop != StopReason::ContextFull) continue;
                full++;
                hidden += s.continue_reply(nullptr).stop != StopReason::ContextFull;
            } else {
                owed++;
                for (int k = 0; k < 2; k++) if (!error_of([&] { s.reply("new question", nullptr); }).empty()) { stuck++; break; }
            }
        }
    }
    check(owed > 0 && stuck == 0, "a new question while a call waits, in a nearly full context: " + std::to_string(stuck) + " of " + std::to_string(owed) + " block every question");
    check(full > 0 && hidden == 0, "a result that does not fit: " + std::to_string(hidden) + " of " + std::to_string(full) + " end as a normal turn");
}

static void first_pass() {
    SCRIPT = {say("Hi there.")};
    Session s(config(512, 32));
    s.begin("sys");
    s.reply("Hello", nullptr);
    s.idle_work();
    s.speculate("Who", 20, nullptr);   // its tokens are drafts for the next text
    const std::string err = [&] {
        int n = 0;
        ON_FORWARD = [&n] { if (++n == 1) throw std::runtime_error("failed"); };
        return error_of([&] { s.speculate("Who are", 20, nullptr); });
    }();
    ON_FORWARD = nullptr;
    const bool running = s.speculating();
    s.reply("Who are", nullptr);
    check(!err.empty() && !running, "a first pass that fails leaves no reply running");
}

// The oldest turns are dropped whole when the context fills: what stays is the context of a
// conversation that has only had the turns that stay.
static void eviction() {
    const int turns = 40;
    auto ask = [](Session &s, int n) {
        SCRIPT = {say("This is answer " + std::to_string(n) + ".")};
        return s.reply("And what is question number " + std::to_string(n) + "?", nullptr).text;
    };
    Session s(config(512, 32));
    s.begin("sys");
    bool answered = true;
    size_t most = 0;
    for (int n = 0; n < turns; n++) {
        answered = answered && ask(s, n) == "This is answer " + std::to_string(n) + ".";
        most = std::max(most, s.cache_.size());
    }
    const std::string full = context(s);
    const int kept = (int)s.exchanges_.size() - 1;   // the last one is the open turn
    Session fresh(config(512, 32));
    fresh.begin("sys");
    for (int n = turns - kept; n < turns; n++) ask(fresh, n);
    check(answered && most <= 512 && kept > 0 && kept < turns && full == context(fresh),
          "40 turns in a small context: the last " + std::to_string(kept) + " stay, exactly, and nothing else");
}

// What was heard of an interrupted reply stays in the context, with the cut mark, and no more.
static void heard() {
    auto run = [](const std::string &reply, bool cut) {
        SCRIPT = {say(reply)};
        Session s(config(512, 64));
        s.begin("sys");
        s.reply("q", nullptr);
        if (cut) s.truncate_last_reply("One two", " \xE2\x80\xA6");
        SCRIPT = {say("Next.")};
        s.reply("second", nullptr);
        return context(s);
    };
    check(run("One two three four.", true) == run("One two \xE2\x80\xA6", false), "an interrupted reply: the context has what was heard and the cut mark, exactly");
}

static void numbers() {
    bool same = true;
    for (const char *n : {"12345678901234567890", "-9007199254740993", "9007199254740992", "9007199254740991", "-7", "0"})
        same = same && common::Json::parse(n).dump() == n;
    check(same, "whole numbers of any size are written as they were read");
    check(!error_of([] { common::Json::parse(std::string(400, '9')).dump(); }).empty(), "a number out of a double's range is refused as before");
}

int main() {
    injected_texts();
    yielded_results();
    cancelled_results();
    calls();
    full_context();
    first_pass();
    eviction();
    heard();
    numbers();
    printf(fails ? "%d FAILED\n" : "PASS turns\n", fails);
    return fails != 0;
}
