#include "session_internal.h"

namespace g4 {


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

}  // namespace g4
