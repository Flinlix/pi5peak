#include "session_internal.h"

namespace g4 {

// Target distribution over the candidates (temperature, top-k, top-p), as probabilities.
void Session::distribution(const Candidates &c, std::vector<std::pair<double, int32_t>> &p) const {
    p.clear();
    int k = std::max(1, std::min<int>(cfg_.top_k, (int)c.top.size()));
    double mx = c.top[0].first, sum = 0;
    for (int i = 0; i < k; i++) { double v = exp((c.top[i].first - mx) / cfg_.temperature); p.emplace_back(v, c.top[i].second); sum += v; }
    double acc = 0; size_t n = p.size();
    for (size_t i = 0; i < p.size(); i++) { acc += p[i].first / sum; if (acc >= cfg_.top_p) { n = i + 1; break; } }
    p.resize(n);
    double tot = 0; for (auto &e : p) tot += e.first;
    for (auto &e : p) e.first /= tot;
}

double Session::uniform() {
    rng_ ^= rng_ << 13; rng_ ^= rng_ >> 7; rng_ ^= rng_ << 17;
    return (rng_ >> 11) * (1.0 / 9007199254740992.0);
}

// Draw from the distribution, optionally with one token excluded (renormalized).
int32_t Session::draw(const std::vector<std::pair<double, int32_t>> &p, int32_t exclude, int32_t exclude2) {
    auto out = [&](int32_t t) { return t == exclude || t == exclude2; };
    double tot = 0;
    for (auto &e : p) if (!out(e.second)) tot += e.first;
    if (tot <= 0) return p[0].second;
    double r = uniform() * tot;
    for (auto &e : p) { if (out(e.second)) continue; r -= e.first; if (r <= 0) return e.second; }
    for (auto it = p.rbegin(); it != p.rend(); ++it) if (!out(it->second)) return it->second;
    return p[0].second;
}

// The call-opening token is never drawn under withhold, after refuse/limit/3 unreadable calls,
// without declared tools, and when the context has no room left for a call.
int32_t Session::banned() const {
    if (tools_.empty() || tool_opts_.policy == ToolPolicy::Withhold || gen_.withhold || gen_.in_call) return CALL;
    if ((int)cache_.size() + 96 >= cfg_.ctx) return CALL;
    return -1;
}

static int32_t best(const Candidates &c, int32_t ban) {
    for (auto &e : c.top) if (e.second != ban) return e.second;
    return c.top[0].second;
}

int Session::sample(const Candidates &c) {
    const int32_t ban = banned();
    if (cfg_.temperature <= 0.f || c.top.size() == 1) return best(c, ban);
    std::vector<std::pair<double, int32_t>> p;
    distribution(c, p);
    const int32_t t = draw(p, ban);
    return t == ban ? best(c, ban) : t;   // nothing else was left in p
}

// Rows vc[0..nd] of a verify pass over toks[0..nd]: vc[i] predicts the token after toks[i].
// Greedy: accept while the target's argmax equals the draft. Sampling (exact speculative
// sampling with a one-hot draft): accept d with probability p(d); on a rejection draw from
// p without d. Either way the output follows the target's own distribution.
int Session::accept_drafts(const Candidates *vc, const std::vector<int32_t> &toks, int nd, int32_t &bonus, double u0) {
    int i = 0;
    const int32_t ban = banned();
    if (cfg_.temperature <= 0.f) {
        while (i < nd && best(vc[i], ban) == toks[i + 1]) i++;
        bonus = best(vc[i], ban);
        return i;
    }
    std::vector<std::pair<double, int32_t>> p;
    for (;; i++) {
        distribution(vc[i], p);
        if (i == nd) { bonus = draw(p, ban); if (bonus == ban) bonus = best(vc[i], ban); return i; }
        double pd = 0;
        if (toks[i + 1] != ban)
            for (auto &e : p) if (e.second == toks[i + 1]) pd = e.first;
        const double u = i == 0 && u0 >= 0 ? u0 : uniform();
        if (u >= pd) { bonus = draw(p, toks[i + 1], ban); if (bonus == ban) bonus = best(vc[i], ban); return i; }
    }
}

// Whether accept_drafts accepts the first draft d1 given row 0 (u0: its uniform draw, sampling)
bool Session::first_accepted(const Candidates &c0, int32_t d1, double u0) const {
    const int32_t ban = banned();
    if (cfg_.temperature <= 0.f) return best(c0, ban) == d1;
    if (d1 == ban) return false;
    std::vector<std::pair<double, int32_t>> p;
    distribution(c0, p);
    double pd = 0;
    for (auto &e : p) if (e.second == d1) pd = e.first;
    return u0 < pd;
}

// ---- reply generation as a resumable state machine (needed for speculative pre-generation)

bool Session::gen_start(const std::string &utext, bool spec, const std::atomic<bool> *cancel, const std::vector<int32_t> &drafts, const TextCallback &on_text) {
    if (user_text_start_ < 0) throw std::runtime_error("reply: no conversation begun");
    flush_pending(cancel);
    if (cancelled(cancel) || !pending_.empty()) return false;
    gen_ = Gen();
    gen_.user_text = utext;
    gen_.spec = spec;
    gen_.calls_left = tool_opts_.max_calls;
    gen_.t0 = now_ms();
    auto toks = tok_->encode_text(utext);
    toks.insert(toks.end(), kGenPrompt.begin(), kGenPrompt.end());
    int c = 0, have = (int)cache_.size() - user_text_start_;
    while (c < (int)toks.size() - 1 && c < have && cache_[user_text_start_ + c] == toks[c]) c++;
    cut_to(user_text_start_ + c);
    std::vector<int32_t> rest(toks.begin() + c, toks.end());
    evict_if_needed((int)rest.size() + cfg_.max_reply_tokens + 8);
    gen_.st.n_prefilled = (int)rest.size();
    const int nd = std::min<int>((int)drafts.size(), kMaxOut - 1);
    // with a stale reply (to an earlier text) as drafts, the question's last chunk and the drafts
    // go through one forward pass, with logits for the question's last token and each draft
    // (decision 0019): a rejected stale reply then costs its rows, not a pass of its own
    std::vector<int32_t> chunk;
    if (nd == 0) {
        decode(rest, true, &gen_.cand, cancel);
    } else {
        const int B = model_->options().max_batch;
        const int n_chunk = std::min<int>((int)rest.size(), B - nd);
        decode(std::vector<int32_t>(rest.begin(), rest.end() - n_chunk), false, nullptr, cancel);
        chunk.assign(rest.end() - n_chunk, rest.end());
    }
    if (cancelled(cancel)) {
        // nothing asked: the question stays as far as it was decoded, like a partial
        cut_to(std::min<int>((int)cache_.size(), user_text_start_ + (int)toks.size() - (int)kGenPrompt.size()));
        return false;
    }
    // (active only once the pass is done: one that throws leaves no reply)
    if (nd == 0) {
        gen_.active = true;
        gen_.st.t_prefill_ms = now_ms() - gen_.t0;
        gen_.reply_start = (int)cache_.size();
        gen_.h.assign(model_->hidden(0), model_->hidden(0) + kEmbd);
        gen_.next = sample(gen_.cand);
        return true;
    }
    std::vector<int32_t> vt = {rest.back()};
    vt.insert(vt.end(), drafts.begin(), drafts.begin() + nd);
    Candidates vc[kMaxOut];
    std::vector<int32_t> pass(chunk.begin(), chunk.end() - 1);
    pass.insert(pass.end(), vt.begin(), vt.end());
    // with 3 drafts or more the LM head screens the question's row first and the drafts' rows
    // only if the first draft is accepted (decision 0026): a stale reply is often rejected at
    // once. Under sampling the first draw of accept_drafts is made before the pass, so the draws
    // stay in order.
    const double u0 = cfg_.temperature > 0.f ? uniform() : -1;
    const Model::MoreRows more = [&](const Candidates &c0) { return first_accepted(c0, vt[1], u0); };
    model_->forward(pass.data(), (int)pass.size(), (int)cache_.size(), (int)vt.size(), vc,
                    th(pass.size() > vt.size() ? cfg_.threads_batch : cfg_.threads_verify), nd >= 3 ? &more : nullptr);
    cache_.insert(cache_.end(), chunk.begin(), chunk.end() - 1);
    const int pos = (int)cache_.size();
    int32_t bonus = -1;
    int a = accept_drafts(vc, vt, nd, bonus, u0);
    gen_.active = true;
    gen_.st.n_stale_drafted = nd; gen_.st.n_stale_accepted = a;
    cache_.insert(cache_.end(), vt.begin(), vt.begin() + a + 1);
    gen_.st.t_prefill_ms = now_ms() - gen_.t0;
    gen_.reply_start = pos + 1;
    gen_.h.assign(model_->hidden(a), model_->hidden(a) + kEmbd);
    for (int j = 0; j < a; j++) {
        Emit e = gen_emit(vt[j + 1], on_text, cancel);
        if (e == E_GO) continue;
        cut_to(gen_.reply_start + (int)gen_.gen.size());
        if (e == E_PAUSE) { gen_.next = vt[j + 1]; gen_.h.assign(model_->hidden(j), model_->hidden(j) + kEmbd); return true; }
        if (e == E_CALL) { handle_call(cancel); return true; }
        gen_.done = true;
        return true;
    }
    gen_.next = bonus;
    return true;
}

void Session::deliver(const std::string &piece_raw, const TextCallback &on_text) {
    std::string piece_in = piece_raw;
    if (gen_.after_result && !piece_in.empty()) {
        // text after a tool result starts a new paragraph if it would join the text before
        auto sp = [](char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; };
        if (gen_.last_out && !sp(gen_.last_out) && !sp(piece_in[0])) piece_in = "\n\n" + piece_in;
        gen_.after_result = false;
    }
    if (!piece_in.empty()) gen_.last_out = piece_in.back();
    if (gen_.spec) { gen_.buffered.push_back(piece_in); return; }
    // hold back an incomplete UTF-8 sequence (byte-fallback tokens) until it is complete
    std::string piece = gen_.utf8_hold + piece_in;
    gen_.utf8_hold.clear();
    size_t cut = piece.size();
    for (size_t i = piece.size(), back = 0; i > 0 && back < 4; i--, back++) {
        unsigned char c = (unsigned char)piece[i - 1];
        if ((c & 0xC0) == 0x80) continue;          // continuation byte
        size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        if (piece.size() - (i - 1) < need) cut = i - 1;
        break;
    }
    gen_.utf8_hold = piece.substr(cut);
    piece.resize(cut);
    if (piece.empty()) return;
    ReplyStats &st = gen_.st;
    if (on_text) on_text(piece);
    double tn = now_ms() - gen_.t0;
    if (st.n_delivered == 0) st.t_first_text_ms = tn;
    st.n_delivered++;
    if (st.t_first_sentence_ms < 0) {
        // a sentence ends at . ! ? or a newline that follows some letters or digits
        for (unsigned char ch : piece) {
            if (std::isalnum(ch) || ch >= 0x80) gen_.has_content = true;
            else if (gen_.has_content && (ch == '.' || ch == '!' || ch == '?' || ch == '\n')) {
                st.t_first_sentence_ms = tn; st.n_first_sentence_tokens = st.n_delivered; break;
            }
        }
    }
}

// Emit one token. E_STOP: the reply stops (the token is not part of it); E_PAUSE: a
// speculative reply wrote a tool call up to its closing token (no tool runs while the user
// speaks; the live reply goes on from this token and runs it); E_CALL: a call is complete
// (handle_call).
Session::Emit Session::gen_emit(int32_t t, const TextCallback &on_text, const std::atomic<bool> *cancel) {
    ReplyStats &st = gen_.st;
    if (gen_.in_call && (t == END_TURN || t == EOS || t == TOOL_RESP)) t = CALL_END;   // a turn end inside a call closes it
    if (t == END_TURN || t == EOS || t == TOOL_RESP) { st.stop = StopReason::EndOfTurn; return E_STOP; }
    // while the user speaks a call may be written, but it runs only once the reply is live
    if (t == CALL_END && gen_.spec) return E_PAUSE;
    if (t == CALL && !gen_.in_call) {
        gen_.in_call = true;
        gen_.in_thought = false;   // a call ends a thought that was not closed
        gen_.call_start = (int)gen_.gen.size();
        gen_.call_text.clear();
    }
    gen_.gen.push_back(t);
    st.n_generated++;
    if (t == CHANNEL && !gen_.in_call) gen_.in_thought = true;
    if (gen_.in_thought || t == CHANNEL_END) {   // thoughts and channel tags are kept, never shown
        gen_.pieces.emplace_back();
        if (t == CHANNEL_END) gen_.in_thought = false;
    } else if (gen_.in_call) {   // no part of a call is shown
        gen_.pieces.emplace_back();
        if (t == CALL_END) { gen_.in_call = false; return E_CALL; }
        if (t != CALL) gen_.call_text += tok_->piece(t);
    } else {
        const std::string piece = tok_->piece(t);
        gen_.pieces.push_back(piece);
        st.text += piece;
        deliver(piece, on_text);  // stream first, decode after (the decode is the slow part)
    }
    auto stop = [&](StopReason r) {
        drop_open_call();
        st.stop = r;
        return E_STOP;
    };
    if (cancelled(cancel) && !gen_.spec) return stop(StopReason::Interrupted);
    if (st.n_generated >= cfg_.max_reply_tokens) return stop(StopReason::TokenLimit);
    if ((int)cache_.size() + kMaxOut + 8 >= cfg_.ctx) return stop(StopReason::ContextFull);
    return E_GO;
}


bool Session::gen_step(const TextCallback &on_text, const std::atomic<bool> *cancel) {
    if (!gen_.active || gen_.done || gen_.waiting) return false;
    ReplyStats &st = gen_.st;
    int32_t t = gen_.next;
    Emit e = gen_emit(t, on_text, cancel);
    if (e == E_PAUSE) return false;
    if (e == E_STOP) { cut_to(gen_.reply_start + (int)gen_.gen.size()); gen_.done = true; return false; }
    if (e == E_CALL) { handle_call(cancel); return !gen_.done && !gen_.waiting; }
    if (!drafter_) {
        decode({t}, true, &gen_.cand, nullptr);
        gen_.next = sample(gen_.cand);
        return true;
    }
    // speculative decoding with the MTP drafter (greedy, exact: the verify pass computes
    // bitwise what single-token decoding would)
    Candidates vc[kMaxOut];
    const int pos = (int)cache_.size();
    std::vector<int32_t> toks = {t};
    std::vector<float> hh = gen_.h, h2(kEmbd);
    const int32_t ban = banned();
    for (int k = 0; k < cfg_.spec_k_max && k + 1 < kMaxOut; k++) {
        float conf = 1.f;
        int32_t d = drafter_->step(toks.back(), hh.data(), pos, h2.data(), &conf);  // all drafts at pos (as the reference; pos+k measured: no gain)
        if (conf < cfg_.spec_p_min || d == ban) break;
        toks.push_back(d);
        hh.swap(h2);
        if (d == END_TURN || d == CALL_END) break;
    }
    const int nd = (int)toks.size() - 1;
    model_->forward(toks.data(), (int)toks.size(), pos, (int)toks.size(), vc, th(nd > 0 ? cfg_.threads_verify : cfg_.threads_decode));
    int32_t bonus = -1;
    int i = accept_drafts(vc, toks, nd, bonus);
    st.n_drafted += nd; st.n_accepted += i;
    cache_.insert(cache_.end(), toks.begin(), toks.begin() + i + 1);  // t and the accepted drafts
    memcpy(gen_.h.data(), model_->hidden(i), kEmbd * sizeof(float));
    for (int j = 1; j <= i; j++) {
        Emit e2 = gen_emit(toks[j], on_text, cancel);
        if (e2 == E_GO) continue;
        // keep in the cache only what was emitted (an accepted end of turn is redone by the closing)
        cut_to(gen_.reply_start + (int)gen_.gen.size());
        if (e2 == E_PAUSE) { gen_.next = toks[j]; memcpy(gen_.h.data(), model_->hidden(j - 1), kEmbd * sizeof(float)); return false; }
        if (e2 == E_CALL) { handle_call(cancel); return !gen_.done && !gen_.waiting; }
        gen_.done = true;
        return false;
    }
    gen_.next = bonus;
    return true;
}

ReplyStats Session::gen_finish() {
    // tokens emitted but not yet decoded go first in the work ahead
    const std::vector<int32_t> &gen = gen_.gen;
    {
        int decoded = (int)cache_.size() - gen_.reply_start;
        pending_.assign(gen.begin() + decoded, gen.end());
        pending_.insert(pending_.end(), kCloseAndOpenUser.begin(), kCloseAndOpenUser.end());
    }
    last_reply_start_ = gen_.reply_start;
    last_reply_end_ = gen_.reply_start + (int)gen.size();
    last_reply_gen_ = gen;
    last_reply_pieces_ = gen_.pieces;
    last_reply_tool_end_ = gen_.last_tool_end;
    gen_.st.t_total_ms = now_ms() - gen_.t0;
    gen_.active = false;
    return gen_.st;
}

void Session::gen_abort() {
    // The cache keeps what was decoded; the next action compares and cuts from where it differs.
    gen_ = Gen();
}

bool Session::speculate(const std::string &text, int max_tokens, const std::function<bool()> &should_stop) {
    close_open_tool_turn();
    const std::string utext = trim(text);
    if (utext.empty()) return false;
    if (!(gen_.active && gen_.spec && gen_.user_text == utext)) {
        std::vector<int32_t> stale;
        if (cfg_.stale_drafts) stale = gen_.active && gen_.spec && !gen_.gen.empty() ? gen_.gen : stale_;
        stale_.clear();
        if (gen_.active) gen_abort();
        if (!gen_start(utext, true, nullptr, stale, nullptr)) return false;
    }
    while (!gen_.done && (int)gen_.buffered.size() < max_tokens && !(should_stop && should_stop()))
        if (!gen_step(nullptr, nullptr)) break;
    return true;
}

ReplyStats Session::reply(const std::string &text, const TextCallback &on_text, const std::atomic<bool> *cancel) {
    close_open_tool_turn();
    const std::string utext = trim(text);
    // a new question: the previous reply can no longer be truncated (it was heard)
    last_reply_start_ = last_reply_end_ = -1;
    const bool exact = gen_.active && gen_.spec && gen_.user_text == utext;
    if (exact) {
        // the speculative reply answered this text: hand over what it has, go on live
        gen_.spec = false;
        gen_.t0 = now_ms();
        gen_.st.n_spec_tokens = (int)gen_.buffered.size();
        gen_.st.n_prefilled = 0;
        gen_.st.t_prefill_ms = 0;
        std::vector<std::string> buf;
        buf.swap(gen_.buffered);
        for (auto &p : buf) deliver(p, on_text);
        if (cancelled(cancel) && !gen_.done) {
            drop_open_call();
            cut_to(gen_.reply_start + (int)gen_.gen.size());
            gen_.st.stop = StopReason::Interrupted;
            gen_.done = true;
        }
    } else {
        std::vector<int32_t> stale;
        if (cfg_.stale_drafts) stale = gen_.active && gen_.spec && !gen_.gen.empty() ? gen_.gen : stale_;
        stale_.clear();
        if (gen_.active) gen_abort();
        if (!gen_start(utext, false, cancel, stale, on_text)) {
            ReplyStats st; st.stop = StopReason::Interrupted;
            return st;
        }
    }
    while (gen_step(on_text, cancel)) {}
    if (gen_.waiting) return gen_.st;   // yield: the turn waits for the tool results
    return gen_finish();
}

void Session::truncate_last_reply(const std::string &keep_text, const std::string &cut_mark) {
    if (tool_results_owed()) throw std::runtime_error("truncate_last_reply: the newest message holds a tool call");
    if (gen_.active) gen_abort();
    stale_.clear();
    if (last_reply_start_ < 0) return;  // nothing to truncate (no reply in this turn)
    // tokens wholly inside keep_text
    // A token stays when all its non-whitespace characters are matched by keep_text in order;
    // whitespace may differ (clients join trimmed sentences with their own separators).
    size_t kp = 0; int k = 0;
    auto ws = [](char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; };
    for (; k < (int)last_reply_pieces_.size(); k++) {
        const std::string &p = last_reply_pieces_[k];
        size_t save = kp; bool ok = true;
        for (char c : p) {
            if (ws(c)) continue;
            while (kp < keep_text.size() && ws(keep_text[kp])) kp++;
            if (kp >= keep_text.size() || keep_text[kp] != c) { ok = false; break; }
            kp++;
        }
        if (!ok) { kp = save; break; }
    }
    // a kept reply never ends in whitespace-only tokens (the template trims a reply's text)
    auto blank = [&](const std::string &p) { if (p.empty()) return false; for (char c : p) if (!ws(c)) return false; return true; };
    while (k > 0 && blank(last_reply_pieces_[k - 1])) k--;
    k = std::max(k, std::min(last_reply_tool_end_, (int)last_reply_gen_.size()));   // the turn keeps its tokens up to its last call
    bool cut = false;   // text (not only whitespace) of the reply was dropped
    for (int j = k; j < (int)last_reply_pieces_.size() && !cut; j++) cut = !last_reply_pieces_[j].empty() && !blank(last_reply_pieces_[j]);
    std::vector<int32_t> gen = last_reply_gen_;
    gen.resize(k);
    std::vector<std::string> pieces(last_reply_pieces_.begin(), last_reply_pieces_.begin() + k);
    std::string mark = cut_mark;
    if (k == 0) while (!mark.empty() && ws(mark[0])) mark.erase(0, 1);   // nothing kept: no leading space
    if (cut && !mark.empty())
        for (int32_t t : tok_->encode_text(mark)) { gen.push_back(t); pieces.push_back(tok_->piece(t)); }
    {
        // the cache may hold more of the reply (and its closing), or less (work still ahead)
        int cs = (int)cache_.size();
        if (cs > last_reply_start_ + k) {
            cut_to(last_reply_start_ + k);
            cs = (int)cache_.size();
            if (exchanges_.back().start >= cs) exchanges_.pop_back();
        }
        std::vector<int32_t> np;
        if (cs < last_reply_start_) np.assign(pending_.begin(), pending_.begin() + (last_reply_start_ - cs));
        const int decoded = std::max(0, cs - last_reply_start_);
        np.insert(np.end(), gen.begin() + decoded, gen.end());
        np.insert(np.end(), kCloseAndOpenUser.begin(), kCloseAndOpenUser.end());
        pending_ = np;
    }
    last_reply_pieces_ = pieces;
    last_reply_gen_ = gen;
    last_reply_end_ = last_reply_start_ + (int)gen.size();
}

}  // namespace g4
