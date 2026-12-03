// Tool calling with the real model: registry, refuse, withhold, yield (+ a new question while a
// result is owed, + max_calls), inject, truncation after a tool reply. Each scenario prints one
// JSON line {name, tools, messages, cache}; tests/tool_check.py renders the messages with the
// chat template and compares with the cache (rule 6). Progress goes to stderr; a failed
// behaviour check is printed there as FAIL and makes the exit status 1.
#include <cstdio>
#include <string>
#include <vector>
#include "common/json.h"
#include "../src/session.h"
using namespace g4;

static common::Json S(const std::string &v) { return common::Json::str_of(v); }
static common::Json obj() { common::Json o; o.kind = common::Json::Obj; return o; }
static common::Json arr() { common::Json o; o.kind = common::Json::Arr; return o; }
static common::Json msg(const std::string &role, const std::string &content) { common::Json m = obj(); m.obj.emplace_back("role", S(role)); m.obj.emplace_back("content", S(content)); return m; }

// the assistant message(s) for one reply: calls with their results, then the text
static void add_reply(common::Json &msgs, const ReplyStats &r, const std::string &text) {
    common::Json a = msg("assistant", text);
    common::Json calls = arr();
    std::vector<common::Json> results;
    for (auto &c : r.tool_calls) {
        if (c.status == "unfinished") continue;
        common::Json f = obj(); f.obj.emplace_back("name", S(c.name)); f.obj.emplace_back("arguments", c.arguments.kind == common::Json::Obj ? c.arguments : obj());
        common::Json tc = obj(); tc.obj.emplace_back("id", S(c.id)); tc.obj.emplace_back("function", f);
        calls.arr.push_back(tc);
        common::Json t = msg("tool", c.result); t.obj.emplace_back("tool_call_id", S(c.id));
        results.push_back(t);
    }
    if (!calls.arr.empty()) a.obj.emplace_back("tool_calls", calls);
    msgs.arr.push_back(a);
    for (auto &t : results) msgs.arr.push_back(t);
}
static void dump(const char *name, Session &s, const common::Json &tools, const common::Json &msgs) {
    s.idle_work();
    common::Json o = obj();
    o.obj.emplace_back("name", S(name)); o.obj.emplace_back("tools", tools); o.obj.emplace_back("messages", msgs);
    o.obj.emplace_back("cache", S(s.cache_text()));
    printf("%s\n", o.dump().c_str());
    fflush(stdout);
}
static void show(const char *what, const ReplyStats &r) {
    fprintf(stderr, "[%s] stop %d, text: %s\n", what, (int)r.stop, r.text.c_str());
    for (auto &c : r.tool_calls) fprintf(stderr, "   call %s %s %s -> %s (%s)\n", c.id.c_str(), c.name.c_str(), c.arguments.dump().c_str(), c.result.c_str(), c.status.c_str());
}

static int fails = 0;
static void fail(const char *what) { fprintf(stderr, "FAIL %s\n", what); fails++; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: tool_test <model.g4w> [tools.json]\n"); return 2; }
    SessionConfig cfg; cfg.model_path = argv[1]; cfg.max_reply_tokens = 80; cfg.kv_cache_dir = "-";
    Session s(cfg);
    common::Json tools = common::Json::parse(common::read_file(argc > 2 ? argv[2] : "tests/data/tools_live.json"));
    std::vector<ToolSpec> specs;
    for (auto &t : tools.arr) specs.push_back(ToolSpec::from_json(t));
    const std::string sys = "Du bist ein Sprachassistent. Antworte kurz auf Deutsch. Nutze die Werkzeuge, wenn sie helfen.";
    int runs = 0;
    ToolOptions reg; reg.policy = ToolPolicy::Registry; reg.max_calls = 3;
    reg.runner = [&](const ToolCall &c) -> std::string {
        runs++;
        if (c.name == "get_time") return "14:32";
        if (c.name == "set_timer") return "{\"ok\": true, \"id\": 7}";
        throw std::runtime_error("no such tool here");
    };

    common::Json m;
    auto fresh = [&](const ToolOptions &o) {   // each scenario in its own conversation
        s.begin(sys, specs);
        s.set_tool_options(o);
        m = arr(); m.arr.push_back(msg("system", sys));
    };
    auto ask = [&](const char *q, const char *label) {
        ReplyStats r = s.reply(q, nullptr, nullptr);
        show(label, r);
        m.arr.push_back(msg("user", q));
        return r;
    };

    // 1 registry: two questions
    fresh(reg);
    for (const char *q : {"Wie spät ist es?", "Stell bitte einen Timer auf fünf Minuten."}) { ReplyStats r = ask(q, q); add_reply(m, r, r.text); }
    dump("registry", s, tools, m);

    // 2 yield: hand over, inject, continue; then a call left owed by a new question (not_run)
    ToolOptions y; y.policy = ToolPolicy::Yield;
    fresh(y);
    ReplyStats r = ask("Wie spät ist es gerade?", "yield");
    if (r.stop == StopReason::ToolCall) {
        std::string before = r.text;
        s.inject_tool_result(r.tool_calls.back().id, "09:05");
        ReplyStats r2 = s.continue_reply(nullptr, nullptr);
        show("yield continued", r2);
        r.tool_calls.back().result = "09:05";
        r.text = before + r2.text;
    } else { fail("yield: no call"); }
    add_reply(m, r, r.text);
    r = ask("Stell einen Timer auf zehn Minuten.", "yield owed");
    if (r.stop == StopReason::ToolCall) {
        common::Json nr = obj(); nr.obj.emplace_back("error", S("not_run")); nr.obj.emplace_back("message", S("the call was not run: the user asked something new"));
        r.tool_calls.back().result = nr.dump();
    } else { fail("yield owed: no call"); }
    add_reply(m, r, r.text);
    s.set_tool_options(reg);
    r = ask("Danke, das war alles.", "after owed");
    add_reply(m, r, r.text);
    dump("yield", s, tools, m);

    // 3 inject, then a question that needs it
    fresh(reg);
    s.inject("Der Nutzer heißt Max und wohnt in Musterstadt.");
    m.arr.push_back(msg("system", "Der Nutzer heißt Max und wohnt in Musterstadt."));
    r = ask("Wie heiße ich?", "inject");
    add_reply(m, r, r.text);
    dump("inject", s, tools, m);

    // 4 truncation of a reply after a tool result: keep its first two words
    fresh(reg);
    r = ask("Wie spät ist es eigentlich?", "truncate");
    std::string keep;
    { int w = 0; for (char c : r.text) { if (c == ' ' && ++w == 2) break; keep += c; } }
    s.truncate_last_reply(keep);
    fprintf(stderr, "kept: \"%s\"\n", keep.c_str());
    add_reply(m, r, keep);
    r = ask("Und welcher Tag ist heute?", "after truncate");
    add_reply(m, r, r.text);
    dump("truncate after tool", s, tools, m);

    // 5 refuse
    fresh(ToolOptions());
    r = ask("Wie spät ist es?", "refuse");
    add_reply(m, r, r.text);
    dump("refuse", s, tools, m);

    // 6 withhold (a thought channel the model may write is kept as generated; the template would strip it)
    ToolOptions wh; wh.policy = ToolPolicy::Withhold;
    fresh(wh);
    r = ask("Stell einen Timer auf zwei Minuten.", "withhold");
    if (!r.tool_calls.empty()) fail("withhold: a call was made");
    add_reply(m, r, r.text);
    dump("withhold", s, tools, m);
    // 7 speculation while the user speaks stops before a call; the live reply runs it
    fresh(reg);
    const int runs_before = runs;
    s.user_partial("Wie spät", nullptr);
    s.speculate("Wie spät ist es?", 40, nullptr);
    fprintf(stderr, "[speculate] %d tokens buffered, runs during speculation: %d\n", s.speculated_tokens(), runs - runs_before);
    if (runs != runs_before) fail("speculate: a tool ran while the user spoke");
    r = ask("Wie spät ist es?", "after speculation");
    add_reply(m, r, r.text);
    dump("speculation", s, tools, m);
    // 8 yield under max_calls (0013): the last allowed call's failure says "do not call again"
    // and no call follows it; past the limit the engine answers the call itself
    ToolOptions yl; yl.policy = ToolPolicy::Yield; yl.max_calls = 1;
    fresh(yl);
    r = ask("Wie spät ist es jetzt?", "yield limit");
    if (r.stop == StopReason::ToolCall) {
        const std::string raw = "{\"error\": \"unavailable\", \"message\": \"the clock is not set\"}";
        bool failed = false;
        const std::string worded = tools::normalize_result(raw, false, failed);
        s.inject_tool_result(r.tool_calls.back().id, raw);
        ReplyStats r2 = s.continue_reply(nullptr, nullptr);
        show("yield limit continued", r2);
        if (r2.stop == StopReason::ToolCall || !r2.tool_calls.empty()) fail("yield limit: a call after the last allowed one");
        r.tool_calls.back().result = worded;   // the cache must hold this wording (checked against the template)
        r.text += r2.text;
    } else { fail("yield limit: no call"); }
    add_reply(m, r, r.text);
    yl.max_calls = 0;
    s.set_tool_options(yl);
    r = ask("Stell einen Timer auf zehn Minuten.", "yield past the limit");
    if (r.stop == StopReason::ToolCall) fail("yield past the limit: the call was handed over");
    else if (r.tool_calls.empty() || r.tool_calls[0].status != "limit") fail("yield past the limit: no call answered tool_limit_reached");
    add_reply(m, r, r.text);
    dump("yield limit", s, tools, m);
    fprintf(stderr, "registry runs: %d\n", runs);
    return fails ? 1 : 0;
}
