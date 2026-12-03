#include "session_internal.h"

namespace g4 {

// A call cut midway is not kept (the caller cuts the cache, too).
void Session::drop_open_call() {
    if (!gen_.in_call) return;
    ToolCall c; c.status = "unfinished"; c.text = gen_.call_text;
    gen_.st.tool_calls.push_back(c);
    gen_.gen.resize(gen_.call_start); gen_.pieces.resize(gen_.call_start);
    gen_.in_call = false;
}

// Tokens of the reply that are not decoded yet (at most the last one) and the response block
// go into the cache; the model goes on after it (with_open: write the <|tool_response> too).
// Cancelled, the reply ends as interrupted, and what is not decoded goes first in the work ahead.
void Session::write_response(const std::string &name, const std::string &text_in, bool with_open, const std::atomic<bool> *cancel) {
    std::vector<int32_t> toks;
    const int have = (int)cache_.size() - gen_.reply_start;
    for (int k = std::max(0, have); k < (int)gen_.gen.size(); k++) toks.push_back(gen_.gen[k]);
    std::string text = text_in;
    std::vector<int32_t> resp;
    for (int tries = 0;; tries++) {
        resp.clear();
        if (with_open) resp.push_back(TOOL_RESP);
        auto body = response_tokens(*tok_, name, text);
        resp.insert(resp.end(), body.begin(), body.end());
        const int room = cfg_.ctx - (int)cache_.size() - (int)toks.size() - kMaxOut - 64;
        if ((int)resp.size() <= room) break;
        if (tries == 8 || text.size() < 64) {   // cannot be written: the turn ends here
            gen_.st.stop = StopReason::ContextFull;
            gen_.done = true;
            return;
        }
        const size_t keep = text_in.size() * std::max(0, room) / (resp.size() + 1) * 9 / 10;
        size_t k = std::min(keep, text.size() / 2);
        while (k > 0 && ((unsigned char)text_in[k] & 0xC0) == 0x80) k--;   // not inside a UTF-8 sequence
        text = text_in.substr(0, k) + "\n(cut: " + std::to_string(k) + " of " + std::to_string(text_in.size()) + " characters kept)";
    }
    toks.insert(toks.end(), resp.begin(), resp.end());
    const size_t before = cache_.size();
    try {
        decode(toks, true, &gen_.cand, cancel);
    } catch (...) {
        cut_to((int)before);   // nothing of it was written: it can be tried again
        throw;
    }
    for (int32_t t : resp) { gen_.gen.push_back(t); gen_.pieces.emplace_back(); }
    gen_.last_tool_end = (int)gen_.gen.size();
    gen_.after_result = true;
    if (cache_.size() < before + toks.size()) {
        gen_.st.stop = StopReason::Interrupted;
        gen_.done = true;
        return;
    }
    gen_.h.assign(model_->hidden(0), model_->hidden(0) + kEmbd);
    gen_.next = sample(gen_.cand);
}

// A complete call (its tokens are in gen_.gen): answer it under the policy.
void Session::handle_call(const std::atomic<bool> *cancel) {
    // a turn's end inside a call was made its end (gen_emit): an accepted draft has put the
    // turn's end into the cache, and the call's end takes its place
    if ((int)cache_.size() == gen_.reply_start + (int)gen_.gen.size() && cache_.back() != gen_.gen.back()) cut_to((int)cache_.size() - 1);
    ReplyStats &st = gen_.st;
    ToolCall call;
    call.text = gen_.call_text;
    gen_.call_text.clear();
    call.id = tools::new_call_id(id_rng_);
    const ToolPolicy pol = tool_opts_.policy;
    // yield spends max_calls as registry does (0013): the limit is then worded and withheld
    // the same way, and the caller is never handed a call past it
    const bool budget = pol == ToolPolicy::Registry || pol == ToolPolicy::Yield;
    if (budget) gen_.calls_left--;   // every call spends one, readable or not
    auto again = [&]() { return budget && gen_.calls_left > 0; };
    std::string name, result;
    common::Json args;
    if (!tools::parse_call(call.text, tools_, name, args)) {
        gen_.unreadable_run++;
        call.name = "unknown"; call.status = "unreadable";
        const bool more = again() && gen_.unreadable_run < 3;
        result = tools::failure("unreadable_call", "the call could not be read", more);
        if (!more) gen_.withhold = true;
    } else {
        gen_.unreadable_run = 0;
        call.name = name; call.arguments = args;
        const ToolSpec *spec = nullptr;
        for (auto &t : tools_) if (t.name == name) spec = &t;
        std::string why;
        if (pol == ToolPolicy::Refuse) {
            call.status = "refused";
            result = tools::failure("tools_not_run", "no tool can be run for this request", false);
            gen_.withhold = true;
        } else if (!spec) {
            call.status = "unknown_tool";
            result = tools::failure("unknown_tool", "no tool named '" + name + "' is registered", again());
        } else if (!(why = tools::check_arguments(*spec, args)).empty()) {
            call.status = "wrong_arguments";
            result = tools::failure("wrong_arguments", why, again());
        } else if (budget && gen_.calls_left < 0) {
            call.status = "limit";
            result = tools::failure("tool_limit_reached", "no tool calls left in this turn; the limit is " + std::to_string(tool_opts_.max_calls), false);
            gen_.withhold = true;
        } else if (pol == ToolPolicy::Withhold || gen_.withhold) {   // no call may open now (banned()): none runs
            call.status = "refused";
            result = tools::failure("tools_not_run", "no tool can be run for this request", false);
            gen_.withhold = true;
        } else if (pol == ToolPolicy::Yield) {
            // hand the call over; the turn waits for inject_tool_result()
            call.status = "ok";
            gen_.owed.push_back(call);
            st.tool_calls.push_back(call);
            std::vector<int32_t> toks;
            const int have = (int)cache_.size() - gen_.reply_start;
            for (int k = std::max(0, have); k < (int)gen_.gen.size(); k++) toks.push_back(gen_.gen[k]);
            toks.push_back(TOOL_RESP);
            gen_.gen.push_back(TOOL_RESP); gen_.pieces.emplace_back();
            decode(toks, false, nullptr, nullptr);
            gen_.waiting = true;
            st.stop = StopReason::ToolCall;
            if (gen_.calls_left <= 0) gen_.withhold = true;   // the budget is spent: no call after this one
            return;
        } else {
            call.status = "ok";
            try {
                if (!tool_opts_.runner) throw std::runtime_error("no runner for the registry policy");
                bool failed = false;
                result = tools::normalize_result(tool_opts_.runner(call), again(), failed);
            } catch (const std::exception &e) {
                result = tools::failure("tool_raised", e.what(), again());
            }
        }
        if (budget && gen_.calls_left <= 0) gen_.withhold = true;
    }
    call.result = result;
    st.tool_calls.push_back(call);
    write_response(call.name, result, true, cancel);
    if (cancelled(cancel)) { st.stop = StopReason::Interrupted; gen_.done = true; }
}

// A new question (or a reset) while a yielded call waits: the call is answered "not run" and
// the turn is closed.
void Session::close_open_tool_turn() {
    if (gen_.active && gen_.resumable) { gen_finish(); return; }   // its result is written: the turn ends with it
    if (!tool_results_owed()) return;
    common::Json nr; nr.kind = common::Json::Obj;
    nr.obj.emplace_back("error", common::Json::str_of("not_run"));
    nr.obj.emplace_back("message", common::Json::str_of("the call was not run: the user asked something new"));
    size_t room = kCloseAndOpenUser.size() + 8;
    for (auto &c : gen_.owed) room += response_tokens(*tok_, c.name, nr.dump()).size() + 1;
    // all but the open exchange can still be dropped
    if (gen_.reply_start + gen_.gen.size() + room > (size_t)cfg_.ctx + (exchanges_.back().start - exchanges_[0].start)) {
        // the answer has no room: the turn ends before the call (or every later question would fail)
        gen_.gen.resize(gen_.call_start); gen_.pieces.resize(gen_.call_start);
        cut_to(gen_.reply_start + gen_.call_start);
        gen_.owed.clear();
        gen_.waiting = false;
        gen_finish();
        return;
    }
    bool first = true;
    for (auto &c : gen_.owed) {
        if (!first) { gen_.gen.push_back(TOOL_RESP); gen_.pieces.emplace_back(); }
        first = false;
        auto body = response_tokens(*tok_, c.name, nr.dump());
        for (int32_t t : body) { gen_.gen.push_back(t); gen_.pieces.emplace_back(); }
    }
    gen_.owed.clear();
    gen_.waiting = false;
    gen_.last_tool_end = (int)gen_.gen.size();
    gen_finish();
}

void Session::set_tool_options(const ToolOptions &o) {
    if (o.policy == ToolPolicy::Registry && !o.runner) throw std::runtime_error("set_tool_options: the registry policy needs a runner");
    if (o.max_calls < 0) throw std::runtime_error("set_tool_options: max_calls must be >= 0");
    if (gen_.active && gen_.spec) gen_abort();   // a speculation under the old policy no longer fits
    tool_opts_ = o;
}

void Session::inject_tool_result(const std::string &id, const std::string &result, const std::atomic<bool> *cancel) {
    if (!tool_results_owed()) throw std::runtime_error("inject_tool_result: no tool call is waiting for a result");
    if (gen_.owed.front().id != id) throw std::runtime_error("results are owed in the order the model asked for them");
    const ToolCall c = gen_.owed.front();
    // worded as under registry: "do not call again" once the reply's calls are spent
    const bool more = gen_.calls_left > 0;
    std::string text;
    try {
        bool failed = false;
        text = tools::normalize_result(result, more, failed);
    } catch (const std::exception &e) {   // an error object that cannot be written (NaN in it)
        text = tools::failure("tool_raised", e.what(), more);
    }
    write_response(c.name, text, false, cancel);   // a throw leaves the call owed
    gen_.owed.erase(gen_.owed.begin());
    gen_.waiting = false;
    gen_.resumable = true;
    for (auto &tc : gen_.st.tool_calls) if (tc.id == id) tc.result = text;
}

ReplyStats Session::continue_reply(const TextCallback &on_text, const std::atomic<bool> *cancel) {
    if (!gen_.active || gen_.spec) throw std::runtime_error("continue_reply: no reply to continue");
    if (gen_.waiting) throw std::runtime_error("continue_reply: a tool result is still owed");
    ReplyStats &st = gen_.st;
    st.text.clear(); st.tool_calls.clear();
    st.n_delivered = 0; st.t_first_text_ms = 0; st.t_first_sentence_ms = -1; st.n_first_sentence_tokens = 0;
    gen_.resumable = false;
    if (!gen_.done) st.stop = StopReason::EndOfTurn;   // else the result did not fit or was cancelled
    gen_.has_content = false;
    gen_.t0 = now_ms();
    while (gen_step(on_text, cancel)) {}
    if (gen_.waiting) return gen_.st;
    return gen_finish();
}

void Session::inject(const std::string &system_text, const std::atomic<bool> *cancel) {
    if (user_text_start_ < 0) throw std::runtime_error("inject: no conversation begun");
    const std::string txt = trim(system_text);
    if (txt.empty()) return;
    close_open_tool_turn();
    if (gen_.active) gen_abort();
    stale_.clear();
    flush_pending(cancel);
    if (!pending_.empty()) throw std::runtime_error("inject: cancelled before the conversation was written");
    // the open user turn's opening (and any partial text) goes; the system turn takes its place
    cut_to(user_text_start_);
    const int n = (int)cache_.size();
    if (n < 3 || cache_[n - 3] != TURN || cache_[n - 2] != USER || cache_[n - 1] != NL) throw std::runtime_error("inject: the cache does not end with an open user turn");
    std::vector<int32_t> t = {TURN, SYSTEM, NL};
    auto body = tok_->encode_text(txt);
    t.insert(t.end(), body.begin(), body.end());
    t.insert(t.end(), {END_TURN, NL, TURN, USER, NL});
    // it and a question with its reply must fit next to the system prompt: nothing is changed if not
    if (sys_end_ + (int)t.size() + cfg_.max_reply_tokens + 64 > cfg_.ctx) throw std::runtime_error("inject: the text is too long for the context");
    evict_if_needed((int)t.size() + 8 - 3);
    const int at = user_text_start_ - 3;
    auto reopen = [&] {   // the user turn's opening again, as before
        cut_to(at);
        decode({TURN, USER, NL}, false, nullptr, nullptr);
    };
    cut_to(at);
    try {
        decode(t, false, nullptr, cancel);
    } catch (...) {
        reopen();
        throw;
    }
    if ((int)cache_.size() < at + (int)t.size()) {
        reopen();
        throw std::runtime_error("inject: cancelled");
    }
    user_text_start_ = (int)cache_.size();
    last_reply_start_ = last_reply_end_ = -1;
}

}  // namespace g4
