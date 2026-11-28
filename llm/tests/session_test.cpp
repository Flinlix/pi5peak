// Session state tests: after each scenario the cache must be exactly the template's render of
// the conversation (system, user turns as final texts, replies as kept), plus the opening of the
// next user turn once the work ahead has run.
#include <atomic>
#include <cstdio>
#include <chrono>
#include <string>
#include <thread>
#include <vector>
#include "../src/session.h"
using namespace g4;
struct Turn { std::string user, reply; };
static std::string render(const std::string &sys, const std::vector<Turn> &turns) {
    std::string o = "<2><105>system\n" + sys + "<106>\n";
    for (auto &t : turns) o += "<105>user\n" + t.user + "<106>\n<105>model\n" + t.reply + "<106>\n";
    return o + "<105>user\n";
}
static int fails = 0;
static void check(const char *name, Session &s, const std::string &sys, const std::vector<Turn> &turns) {
    s.idle_work();
    std::string want = render(sys, turns), got = s.cache_text();
    if (want == got) printf("PASS %s\n", name);
    else { fails++; printf("FAIL %s\n--- want ---\n%s\n--- got ---\n%s\n", name, want.c_str(), got.c_str()); }
}
static std::string first_sentence(const std::string &t) {
    size_t p = t.find_first_of(".!?");
    return p == std::string::npos ? t : t.substr(0, p + 1);
}
int main(int argc, char **argv) {
    SessionConfig cfg; cfg.model_path = argv[1]; cfg.max_reply_tokens = 40; cfg.kv_cache_dir = "-";
    Session s(cfg);
    const std::string sys = "You are a helpful assistant. Answer briefly.";
    std::vector<Turn> conv;
    s.begin(sys);
    check("begin", s, sys, conv);
    // 1 plain reply
    auto r = s.reply("Hello! Who are you?", nullptr, nullptr);
    conv.push_back({"Hello! Who are you?", r.text});
    check("plain reply", s, sys, conv);
    // 2 truncate after the work ahead ran
    r = s.reply("Tell me about the moon.", nullptr, nullptr);
    s.idle_work();
    std::string keep = first_sentence(r.text);
    s.truncate_last_reply(keep);
    conv.push_back({"Tell me about the moon.", keep});
    check("truncate after decode-ahead", s, sys, conv);
    // 3 speculation on the text without punctuation and case: its reply is verified as drafts
    // for the final (decision 0010 removed), then truncated
    s.user_partial("what is the capital of");
    s.speculate("what is the capital of italy", 30, nullptr);
    r = s.reply("What is the capital of Italy?", nullptr, nullptr);
    if (r.n_stale_drafted == 0) { fails++; printf("FAIL expected stale drafts\n"); }
    keep = first_sentence(r.text);
    s.truncate_last_reply(keep);
    conv.push_back({"What is the capital of Italy?", keep});
    check("speculation on another spelling + truncate", s, sys, conv);
    // 4 eager exact match, truncation to nothing ("" spoken)
    s.user_partial("Name a color.");
    s.speculate("Name a color.", 30, nullptr);
    r = s.reply("Name a color.", nullptr, nullptr);
    s.truncate_last_reply("");
    conv.push_back({"Name a color.", ""});
    check("eager exact + truncate to nothing", s, sys, conv);
    // 5 cancelled during prefill, then an interrupt (must not touch the previous reply)
    std::atomic<bool> cancel{true};
    r = s.reply("This question is cancelled at once.", nullptr, &cancel);
    s.truncate_last_reply("");
    // the cancelled question stays as an unanswered prefix; the next question replaces it
    r = s.reply("Count to three.", nullptr, nullptr);
    conv.push_back({"Count to three.", r.text});
    check("cancel during prefill + interrupt", s, sys, conv);
    // 6 speculation on another spelling, no truncation, then a new question before idle work
    s.speculate("say yes", 30, nullptr);
    r = s.reply("Say yes!", nullptr, nullptr);
    std::string r6 = r.text;
    r = s.reply("And now say no.", nullptr, nullptr);
    conv.push_back({"Say yes!", r6});
    conv.push_back({"And now say no.", r.text});
    check("another spelling, then the next question", s, sys, conv);
    // 7 speculation on another question: its reply is verified as drafts (stale), then truncated
    s.user_partial("what is the capital of france");
    s.speculate("what is the capital of france", 30, nullptr);
    r = s.reply("What is the capital of Germany?", nullptr, nullptr);
    printf("  stale drafts accepted %d/%d\n", r.n_stale_accepted, r.n_stale_drafted);
    if (r.n_stale_drafted == 0) { fails++; printf("FAIL expected stale drafts\n"); }
    conv.push_back({"What is the capital of Germany?", r.text});
    check("stale drafts on another question", s, sys, conv);
    s.user_partial("tell me a");
    s.speculate("tell me a joke", 30, nullptr);
    s.user_partial("tell me a fact about");
    r = s.reply("Tell me a fact about bees.", nullptr, nullptr);
    keep = first_sentence(r.text);
    s.truncate_last_reply(keep);
    conv.push_back({"Tell me a fact about bees.", keep});
    check("stale drafts kept across partials + truncate", s, sys, conv);
    // 8 the cut mark: after the kept part, only when text was cut
    r = s.reply("Tell me about the sun.", nullptr, nullptr);
    s.idle_work();
    keep = first_sentence(r.text);
    s.truncate_last_reply(keep, " …");
    conv.push_back({"Tell me about the sun.", keep + (keep.size() < r.text.size() ? " …" : "")});
    check("truncate with cut mark", s, sys, conv);
    r = s.reply("Say hello.", nullptr, nullptr);
    s.truncate_last_reply(r.text, " …");
    conv.push_back({"Say hello.", r.text});
    check("cut mark: nothing cut, no mark", s, sys, conv);
    s.speculate("Name a fruit.", 30, nullptr);
    r = s.reply("Name a fruit.", nullptr, nullptr);
    s.truncate_last_reply("", " …");
    conv.push_back({"Name a fruit.", "…"});
    check("cut mark: nothing heard", s, sys, conv);
    // 7 speculative steps aborted at a layer's end (the release, pipeline decision 0021) are
    // redone from the same state: the reply is the one without aborts
    {
        const std::string q = "Name three animals.";
        s.begin(sys);
        std::atomic<bool> ab{false}, quit{false};
        std::thread flip([&] {
            for (int i = 0; !quit; i++) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40 + 37 * (i % 4)));
                ab = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                ab = false;
            }
        });
        int calls = 0;
        for (; calls < 400 && !s.speculation_finished() && s.speculated_tokens() < 30; calls++) s.speculate(q, 30, nullptr, &ab);
        quit = true;
        flip.join();
        const std::string with = s.reply(q, nullptr, nullptr).text;
        s.begin(sys);
        const std::string without = s.reply(q, nullptr, nullptr).text;
        if (calls > 1 && with == without) printf("PASS aborted speculative steps (%d resumptions)\n", calls - 1);
        else { fails++; printf("FAIL aborted speculative steps (%d resumptions)\n--- with ---\n%s\n--- without ---\n%s\n", calls - 1, with.c_str(), without.c_str()); }
        check("aborted speculative steps: cache", s, sys, {{q, without}});
    }
    printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails != 0;
}
