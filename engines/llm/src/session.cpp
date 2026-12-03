#include "g4/session.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "gguf.h"
#include "mtp.h"
#include "common/newfile.h"
#include "threadpool.h"
#include "tokenizer.h"
#include "weightfile.h"

#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace g4 {

namespace {
constexpr int32_t BOS = 2, TURN = 105, END_TURN = 106, NL = 107, USER = 2364, MODEL = 4368, SYSTEM = 9731, EOS = 1;
// tool tags (docs/reference/gemma4-tool-calling.md)
constexpr int32_t TOOL_DECL = 46, TOOL_DECL_END = 47, CALL = 48, CALL_END = 49, TOOL_RESP = 50;
constexpr int32_t CHANNEL = 100, CHANNEL_END = 101;   // a thought channel (thinking is off; the model may still open one)
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
bool cancelled(const std::atomic<bool> *c) { return c && c->load(std::memory_order_relaxed); }
const std::vector<int32_t> kCloseAndOpenUser = {END_TURN, NL, TURN, USER, NL};
const std::vector<int32_t> kGenPrompt = {END_TURN, NL, TURN, MODEL, NL};
// A tool response block: the frame with its tags, the result as plain text (a tag inside a
// result must not close the block early or forge a call; docs/reference/gemma4-tool-calling.md), and neither
// must the name of a tool that does not exist, which the model wrote
std::vector<int32_t> response_tokens(const Tokenizer &tok, const std::string &name, const std::string &text) {
    std::vector<int32_t> o = tok.encode(tools::response_open(name.find('<') == std::string::npos ? name : "unknown"));
    const auto body = tok.encode_text(text), end = tok.encode(tools::response_close());
    o.insert(o.end(), body.begin(), body.end());
    o.insert(o.end(), end.begin(), end.end());
    return o;
}
}  // namespace

Session::Session(const SessionConfig &cfg) : cfg_(cfg), rng_(cfg.seed) {
    if (cfg_.evict_at <= 0) cfg_.evict_at = std::max(cfg_.ctx / 2, cfg_.ctx - 1024);
    pool_ = std::make_unique<ThreadPool>(std::max(cfg_.threads_batch, std::max(cfg_.threads_decode, cfg_.threads_verify)), cfg_.first_cpu);
    ModelOptions mo; mo.ctx = cfg_.ctx; mo.gemv_threads = cfg_.gemv_threads;
    model_ = std::make_unique<Model>(cfg_.model_path, *pool_, mo);
    if (const WeightFile *wf = model_->weight_file()) {
        // touch the hot weights in the background so the first reply does not page-fault
        // (everything but the per-layer token table, which is only read row by row)
        std::vector<std::string> hot;
        for (int l = 0; l < kLayers; l++)
            for (const char *m : {"wqkv", "wo", "wgate", "wup", "wdown", "winp_gate", "wproj"}) hot.push_back("blk." + std::to_string(l) + "." + m);
        for (const char *m : {"lm_screen2", "ple_proj", "mtp.pre", "mtp.post", "mtp.centroids"}) hot.push_back(m);
        const bool lock = cfg_.mlock;
        prefault_ = std::thread([this, wf, hot, lock] { warm_locked_ = wf->prefault(hot, lock) && lock; });
        try {
            if (cfg_.use_mtp && Drafter::present(*wf)) drafter_ = std::make_unique<Drafter>(*wf, *model_);
            if (drafter_) drafter_->set_threads(pool_.get(), cfg_.threads_draft);
            tok_ = std::make_unique<Tokenizer>(*wf);
        } catch (...) {   // no destructor runs for a constructor that throws: a running thread would end the process
            prefault_.join();
            throw;
        }
    } else {
        if (cfg_.use_mtp && !cfg_.drafter_path.empty()) drafter_ = std::make_unique<Drafter>(cfg_.drafter_path, *model_);
        if (drafter_) drafter_->set_threads(pool_.get(), cfg_.threads_draft);
        vocab_gguf_ = std::make_unique<Gguf>(cfg_.model_path);
        tok_ = std::make_unique<Tokenizer>(*vocab_gguf_);
    }
}

void Session::park() { pool_->park(); }

double Session::wait_warm() {
    double t0 = now_ms();
    if (prefault_.joinable()) prefault_.join();
    return now_ms() - t0;
}

Session::~Session() {
    if (prefault_.joinable()) prefault_.join();
}

void Session::save_weights(const std::string &path) {
    WeightWriter w;
    model_->save(w);
    if (drafter_) drafter_->save(w);
    tok_->save(w);
    w.write(path);
}

// ---- system-prompt KV snapshots (fast startup)
// About 18 KB per token, so a prompt near the full context takes about 75 MB. Each new prompt
// writes one, so the directory is kept at this many bytes, the least recently used going first.
constexpr long long kSnapshotDirBytes = 128ll << 20;

std::string Session::snapshot_path(const std::vector<int32_t> &toks) const {
    if (cfg_.kv_cache_dir == "-") return "";
    std::string dir = cfg_.kv_cache_dir;
    if (dir.empty()) { const char *h = getenv("HOME"); dir = std::string(h ? h : "/tmp") + "/.cache/g4"; }
    uint64_t hsh = 1469598103934665603ull;  // FNV-1a over the tokens and the model file's identity
    auto mix = [&](uint64_t v) { for (int i = 0; i < 8; i++) { hsh ^= (v >> (8 * i)) & 0xff; hsh *= 1099511628211ull; } };
    for (int32_t t : toks) mix((uint32_t)t);
    struct stat st;
    if (stat(cfg_.model_path.c_str(), &st) == 0) { mix((uint64_t)st.st_size); mix((uint64_t)st.st_mtime); }
    char name[64]; snprintf(name, sizeof name, "/sys-%016llx.kv", (unsigned long long)hsh);
    return dir + name;
}

bool Session::load_snapshot(const std::vector<int32_t> &toks) {
    std::string p = snapshot_path(toks);
    if (p.empty()) return false;
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) return false;
    uint32_t n = 0;
    bool ok = fread(&n, 4, 1, f) == 1 && n == toks.size() && (int)n <= model_->ctx();
    std::vector<int32_t> t;
    if (ok) { t.resize(n); ok = fread(t.data(), 4, n, f) == n && t == toks; }
    for (int l = 0; ok && l < kKvLayers; l++) {
        size_t cnt = (size_t)n * head_dim(l);
        ok = fread(model_->kv_k_mut(l), 2, cnt, f) == cnt && fread(model_->kv_v_mut(l), 2, cnt, f) == cnt;
    }
    fclose(f);
    if (ok) {
        cache_ = toks;
        utimensat(AT_FDCWD, p.c_str(), nullptr, 0);   // its mtime marks it as recently used
    }
    return ok;
}

// Drops the least recently used snapshots beyond kSnapshotDirBytes; `keep` (the one just
// written) always stays.
static void prune_snapshots(const std::string &dir, const std::string &keep) {
    DIR *d = opendir(dir.c_str());
    if (!d) return;
    struct Entry { std::string path; long long bytes; struct timespec mtime; };
    std::vector<Entry> files;
    long long total = 0;
    while (dirent *e = readdir(d)) {
        const std::string n = e->d_name;
        if (n.rfind("sys-", 0) != 0 || n.size() < 7 || n.compare(n.size() - 3, 3, ".kv") != 0) continue;
        struct stat st;
        const std::string path = dir + "/" + n;
        if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        total += st.st_size;
        if (path != keep) files.push_back({path, (long long)st.st_size, st.st_mtim});
    }
    closedir(d);
    std::sort(files.begin(), files.end(), [](const Entry &a, const Entry &b) {
        return a.mtime.tv_sec != b.mtime.tv_sec ? a.mtime.tv_sec < b.mtime.tv_sec : a.mtime.tv_nsec < b.mtime.tv_nsec;
    });
    for (const Entry &e : files) {
        if (total <= kSnapshotDirBytes) break;
        if (unlink(e.path.c_str()) == 0) total -= e.bytes;
    }
}

void Session::save_snapshot() {
    std::string p = snapshot_path(cache_);
    if (p.empty()) return;
    std::string dir = p.substr(0, p.rfind('/'));
    std::string cmd_dir = dir;
    for (size_t i = 1; i <= cmd_dir.size(); i++)
        if (i == cmd_dir.size() || cmd_dir[i] == '/') mkdir(cmd_dir.substr(0, i).c_str(), 0755);
    std::unique_ptr<common::NewFile> file;
    try { file = std::make_unique<common::NewFile>(p); } catch (const std::exception &) { return; }   // it only saves time at the next start
    FILE *f = file->f;
    uint32_t n = cache_.size();
    fwrite(&n, 4, 1, f);
    fwrite(cache_.data(), 4, n, f);
    for (int l = 0; l < kKvLayers; l++) {
        size_t cnt = (size_t)n * head_dim(l);
        fwrite(model_->kv_k(l), 2, cnt, f);
        fwrite(model_->kv_v(l), 2, cnt, f);
    }
    try { file->commit(); } catch (const std::exception &) { return; }   // (e.g. a full disk: no short file is left)
    prune_snapshots(dir, p);
}


void Session::decode(const std::vector<int32_t> &toks, bool want_logits, Candidates *out, const std::atomic<bool> *cancel) {
    const int B = model_->options().max_batch;
    for (size_t i = 0; i < toks.size(); i += B) {
        if (cancelled(cancel)) return;
        int m = (int)std::min<size_t>(B, toks.size() - i);
        bool last = i + m == toks.size();
        int nth = th(m > 1 ? cfg_.threads_batch : cfg_.threads_decode);
        model_->forward(toks.data() + i, m, (int)cache_.size(), want_logits && last ? 1 : 0, last ? out : nullptr, nth);
        cache_.insert(cache_.end(), toks.begin() + i, toks.begin() + i + m);
    }
}

void Session::cut_to(int n) {
    if (n < (int)cache_.size()) cache_.resize(n);
}

void Session::begin(const std::string &system_prompt, const std::vector<ToolSpec> &tools) {
    for (size_t i = 0; i < tools.size(); i++)
        for (size_t j = 0; j < i; j++)
            if (tools[i].name == tools[j].name) throw std::runtime_error("begin: two tools are named " + tools[i].name);
    gen_abort();
    tools_ = tools;
    cache_.clear(); pending_.clear(); exchanges_.clear();
    last_reply_start_ = last_reply_end_ = -1;
    user_text_start_ = -1;  // unusable until this begin succeeds
    stale_.clear();
    std::vector<int32_t> t = {BOS};
    std::string sp = trim(system_prompt);
    if (!sp.empty() || !tools_.empty()) {
        t.insert(t.end(), {TURN, SYSTEM, NL});
        auto s = tok_->encode_text(sp);
        t.insert(t.end(), s.begin(), s.end());
        for (auto &tool : tools_) {   // the template writes the declarations right after the text
            t.push_back(TOOL_DECL);
            auto d = tok_->encode(tools::render_declaration(tool));
            t.insert(t.end(), d.begin(), d.end());
            t.push_back(TOOL_DECL_END);
        }
        t.insert(t.end(), {END_TURN, NL});
    }
    sys_end_ = (int)t.size();
    exchanges_.push_back({sys_end_});
    t.insert(t.end(), {TURN, USER, NL});
    last_begin_snapshot_ = load_snapshot(t);
    if (!last_begin_snapshot_) {
        decode(t, false, nullptr, nullptr);
        save_snapshot();
    }
    user_text_start_ = (int)cache_.size();
}

void Session::flush_pending(const std::atomic<bool> *cancel) {
    if (pending_.empty()) return;
    std::vector<int32_t> p;
    p.swap(pending_);
    // the new exchange begins at the <|turn> that opens the next user turn
    int before = (int)cache_.size();
    try {
        evict_if_needed((int)p.size() + 8);
        before = (int)cache_.size();
        decode(p, false, nullptr, cancel);
    } catch (...) {
        // keep what was not decoded as the work ahead, then report
        int done = (int)cache_.size() - before;
        pending_.assign(p.begin() + std::max(0, done), p.end());
        throw;
    }
    int done = (int)cache_.size() - before;
    if (done < (int)p.size()) {  // interrupted: keep the rest for later
        pending_.assign(p.begin() + done, p.end());
        return;
    }
    // p ends with <|turn>user\n
    exchanges_.push_back({(int)cache_.size() - 3});
    user_text_start_ = (int)cache_.size();
}

std::string Session::cache_text() const {
    std::string o;
    for (int32_t t : cache_) o += tok_->is_control(t) ? "<" + std::to_string(t) + ">" : tok_->piece(t);
    return o;
}

bool Session::idle_work(const std::atomic<bool> *cancel) {
    if (pending_.empty()) return false;
    flush_pending(cancel);
    return true;
}

void Session::evict_if_needed(int room) {
    if ((int)cache_.size() + room <= cfg_.evict_at) return;
    // drop whole oldest exchanges (never the system part, never the open exchange)
    int target = cfg_.evict_at / 2;
    // exchanges_[0] is the oldest; the last one is open. The exchange before it (holding the
    // last reply, which a barge-in may still truncate) goes only if nothing else is left.
    size_t k = 1;
    const size_t keep = exchanges_.size() >= 3 ? exchanges_.size() - 2 : exchanges_.size() - 1;
    while (k < keep && (int)cache_.size() - (exchanges_[k].start - exchanges_[0].start) + room > target) k++;
    // clamped before it is read: with only the open exchange (right after begin) k = 1 is past the end
    if (k >= exchanges_.size()) k = exchanges_.size() - 1;
    if ((int)cache_.size() - (exchanges_[k].start - exchanges_[0].start) + room > cfg_.ctx && k < exchanges_.size() - 1) k = exchanges_.size() - 1;
    int a = exchanges_[0].start, b = exchanges_[k].start;
    if (b <= a) {
        if ((int)cache_.size() + room > cfg_.ctx) throw std::runtime_error("context full: question too long for the context");
        return;
    }
    const int d = b - a;
    model_->kv_remove(a, b, (int)cache_.size());
    cache_.erase(cache_.begin() + a, cache_.begin() + b);
    exchanges_.erase(exchanges_.begin(), exchanges_.begin() + k);
    for (auto &e : exchanges_) e.start -= d;
    if (user_text_start_ >= b) user_text_start_ -= d;
    if (last_reply_start_ >= b) { last_reply_start_ -= d; last_reply_end_ -= d; }
    else last_reply_start_ = last_reply_end_ = -1;
}

void Session::user_partial(const std::string &text, const std::atomic<bool> *cancel) {
    if (user_text_start_ < 0) throw std::runtime_error("user_partial: no conversation begun");
    close_open_tool_turn();
    struct Flag { bool &f; Flag(bool &x) : f(x) { f = true; } ~Flag() { f = false; } } speaking(speaking_);
    if (gen_.active) {
        if (gen_.spec && gen_.user_text == trim(text)) return;  // already answered speculatively
        if (gen_.spec && !gen_.gen.empty()) stale_ = gen_.gen;   // kept as drafts for the next speculation
        gen_abort();
    }
    flush_pending(cancel);
    if (!pending_.empty()) return;
    auto toks = tok_->encode_text(trim(text));
    if (toks.empty()) return;
    toks.pop_back();  // the last token may still merge with what follows
    int c = 0, have = (int)cache_.size() - user_text_start_;
    while (c < (int)toks.size() && c < have && cache_[user_text_start_ + c] == toks[c]) c++;
    cut_to(user_text_start_ + c);
    std::vector<int32_t> rest(toks.begin() + c, toks.end());
    evict_if_needed((int)rest.size() + 8 + cfg_.max_reply_tokens);
    decode(rest, false, nullptr, cancel);
}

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
