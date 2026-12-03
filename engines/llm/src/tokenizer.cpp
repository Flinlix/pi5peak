#include "tokenizer.h"

#include <cstring>
#include <queue>
#include <stdexcept>

#include "gguf.h"
#include "weightfile.h"

namespace g4 {

static const std::string kSpace = "\xE2\x96\x81";  // U+2581

static size_t utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 6) return 2;
    if ((c >> 4) == 14) return 3;
    if ((c >> 3) == 30) return 4;
    return 1;
}
static inline uint32_t hash_bytes(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return x;
}

Tokenizer::Tokenizer(const Gguf &g) {
    auto tokens = g.get_str_arr("tokenizer.ggml.tokens");
    auto types = g.get_int_arr("tokenizer.ggml.token_type");
    auto merges = g.get_str_arr("tokenizer.ggml.merges");
    n_ = (int)tokens.size();
    o_types_.assign(types.begin(), types.end());
    o_off_.resize(n_ + 1); o_pc_off_.resize(n_ + 1);
    for (int i = 0; i < n_; i++) {
        o_off_[i] = o_text_.size();
        o_text_.insert(o_text_.end(), tokens[i].begin(), tokens[i].end());
        o_pc_off_[i] = o_pc_text_.size();
        const std::string &t = tokens[i];
        if (o_types_[i] == 6 && t.size() == 6 && t.rfind("<0x", 0) == 0) {
            o_pc_text_.push_back((uint8_t)std::stoi(t.substr(3, 2), nullptr, 16));
        } else {
            for (size_t j = 0; j < t.size();) {
                if (t.compare(j, 3, kSpace) == 0) { o_pc_text_.push_back(' '); j += 3; }
                else o_pc_text_.push_back((uint8_t)t[j++]);
            }
        }
    }
    o_off_[n_] = o_text_.size(); o_pc_off_[n_] = o_pc_text_.size();
    // text -> id: open addressing, first id wins for duplicate texts (as an unordered_map emplace)
    uint32_t cap = 1; while (cap < (uint32_t)n_ * 2) cap <<= 1;
    o_hash_.assign(cap, -1); hash_mask_ = cap - 1;
    for (int i = 0; i < n_; i++) {
        uint32_t h = hash_bytes(tokens[i].data(), tokens[i].size()) & hash_mask_;
        bool dup = false;
        while (o_hash_[h] >= 0) {
            if (tokens[o_hash_[h]] == tokens[i]) { dup = true; break; }
            h = (h + 1) & hash_mask_;
        }
        if (!dup) o_hash_[h] = i;
    }
    text_ = o_text_.data(); off_ = o_off_.data(); pc_text_ = o_pc_text_.data(); pc_off_ = o_pc_off_.data();
    types_ = o_types_.data(); hash_ = o_hash_.data();
    // (left id, right id) -> (rank, merged id); merges whose parts or result are not tokens never apply
    cap = 1; while (cap < (uint32_t)merges.size() * 2) cap <<= 1;
    o_merges_.assign(cap, MergeSlot{~0ull, -1, -1}); merge_mask_ = cap - 1;
    for (size_t r = 0; r < merges.size(); r++) {
        const std::string &m = merges[r];
        size_t sp = m.find(' ', 1);
        if (sp == std::string::npos) continue;
        int32_t a = id_of(m.data(), sp), b = id_of(m.data() + sp + 1, m.size() - sp - 1);
        std::string cat = m.substr(0, sp) + m.substr(sp + 1);
        int32_t c = id_of(cat);
        if (a < 0 || b < 0 || c < 0) continue;
        uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
        uint32_t h = (uint32_t)mix64(key) & merge_mask_;
        bool dup = false;
        while (o_merges_[h].rank >= 0) { if (o_merges_[h].key == key) { dup = true; break; } h = (h + 1) & merge_mask_; }
        if (!dup) o_merges_[h] = MergeSlot{key, (int32_t)r, c};
    }
    merges_ = o_merges_.data();
    for (int i = 0; i < n_; i++) if (types_[i] == 4) user_defined_.emplace_back(tokens[i], i);
}

Tokenizer::Tokenizer(const WeightFile &w) {
    const Blob &o = w.get("tok.off");
    n_ = o.meta[0];
    text_ = w.get("tok.text").data; off_ = (const uint32_t *)o.data;
    pc_text_ = w.get("tok.ptext").data; pc_off_ = (const uint32_t *)w.get("tok.poff").data;
    types_ = (const int32_t *)w.get("tok.types").data;
    const Blob &h = w.get("tok.hash"); hash_ = (const int32_t *)h.data; hash_mask_ = (uint32_t)(h.size / 4 - 1);
    const Blob &m = w.get("tok.merges"); merges_ = (const MergeSlot *)m.data; merge_mask_ = (uint32_t)(m.size / sizeof(MergeSlot) - 1);
    auto pow2 = [](uint64_t v) { return v && !(v & (v - 1)); };
    if (!pow2(h.size / 4) || !pow2(m.size / sizeof(MergeSlot)) || o.size != (size_t)(n_ + 1) * 4)
        throw std::runtime_error("weight file: corrupt tokenizer tables");
    for (int i = 0; i < n_; i++)
        if (types_[i] == 4) user_defined_.emplace_back(std::string((const char *)text_ + off_[i], off_[i + 1] - off_[i]), i);
}

void Tokenizer::save(WeightWriter &w) const {
    w.add("tok.text", text_, off_[n_]);
    w.add("tok.off", off_, (n_ + 1) * 4, n_);
    w.add("tok.ptext", pc_text_, pc_off_[n_]);
    w.add("tok.poff", pc_off_, (n_ + 1) * 4, n_);
    w.add("tok.types", types_, n_ * 4, n_);
    w.add("tok.hash", hash_, (size_t)(hash_mask_ + 1) * 4);
    w.add("tok.merges", merges_, (size_t)(merge_mask_ + 1) * sizeof(MergeSlot));
}

int32_t Tokenizer::id_of(const char *s, size_t n) const {
    uint32_t h = hash_bytes(s, n) & hash_mask_;
    for (;;) {
        int32_t id = hash_[h];
        if (id < 0) return -1;
        if (off_[id + 1] - off_[id] == n && memcmp(text_ + off_[id], s, n) == 0) return id;
        h = (h + 1) & hash_mask_;
    }
}

bool Tokenizer::merge(int32_t l, int32_t r, int32_t &rank, int32_t &result) const {
    if (l < 0 || r < 0) return false;
    uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
    uint32_t h = (uint32_t)mix64(key) & merge_mask_;
    for (;;) {
        const MergeSlot &m = merges_[h];
        if (m.rank < 0) return false;
        if (m.key == key) { rank = m.rank; result = m.result; return true; }
        h = (h + 1) & merge_mask_;
    }
}

void Tokenizer::bpe_word(const std::string &word, std::vector<int32_t> &out) const {
    // A run consisting only of newlines that is itself a token is emitted whole.
    if (word.find_first_not_of('\n') == std::string::npos) {
        int32_t id = id_of(word);
        if (id >= 0) { out.push_back(id); return; }
    }
    // symbols are token ids; a character that is no token keeps id -1 (byte fallback later)
    struct Sym { int prev, next; size_t off, n; int32_t id; };
    std::vector<Sym> sy;
    sy.reserve(word.size());
    for (size_t off = 0; off < word.size();) {
        size_t n = std::min(word.size() - off, utf8_len((unsigned char)word[off]));
        int idx = (int)sy.size();
        sy.push_back({idx - 1, -1, off, n, id_of(word.data() + off, n)});
        off += n;
        if (off < word.size()) sy.back().next = idx + 1;
    }
    struct Big { int rank; int left; int right; size_t len; int32_t result; };
    auto cmp = [](const Big &a, const Big &b) { return a.rank > b.rank || (a.rank == b.rank && a.left > b.left); };
    std::priority_queue<Big, std::vector<Big>, decltype(cmp)> q(cmp);
    auto add = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        int32_t rank, res;
        if (merge(sy[l].id, sy[r].id, rank, res)) q.push({rank, l, r, sy[l].n + sy[r].n, res});
    };
    for (int i = 1; i < (int)sy.size(); i++) add(i - 1, i);
    while (!q.empty()) {
        Big b = q.top(); q.pop();
        Sym &L = sy[b.left], &R = sy[b.right];
        if (L.n == 0 || R.n == 0 || L.next != b.right || L.n + R.n != b.len) continue;
        L.n += R.n; R.n = 0; L.id = b.result;
        L.next = R.next;
        if (R.next >= 0) sy[R.next].prev = b.left;
        add(L.prev, b.left);
        add(b.left, L.next);
    }
    for (int i = 0; i != -1 && !sy.empty(); i = sy[i].next) {
        const Sym &s = sy[i];
        if (s.n == 0) continue;
        if (s.id >= 0) { out.push_back(s.id); continue; }
        static const char *hex = "0123456789ABCDEF";
        for (size_t j = 0; j < s.n; j++) {
            unsigned char ch = (unsigned char)word[s.off + j];
            char buf[7] = {'<', '0', 'x', hex[ch >> 4], hex[ch & 15], '>', 0};
            int32_t bid = id_of(buf, 6);
            if (bid >= 0) out.push_back(bid);
        }
    }
}

void Tokenizer::encode_raw(const std::string &raw, std::vector<int32_t> &out) const {
    std::string s;
    s.reserve(raw.size() * 2);
    for (char c : raw) { if (c == ' ') s += kSpace; else s += c; }
    // pre-split: runs of non-newlines and runs of newlines
    for (size_t i = 0; i < s.size();) {
        size_t j = i;
        bool nl = s[i] == '\n';
        while (j < s.size() && (s[j] == '\n') == nl) j++;
        bpe_word(s.substr(i, j - i), out);
        i = j;
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string &text) const {
    std::vector<int32_t> out;
    // Split out user-defined tokens (always matched in text, like llama.cpp).
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best = std::string::npos; int32_t best_id = -1; size_t best_len = 0;
        for (auto &ud : user_defined_) {
            size_t f = text.find(ud.first, pos);
            if (f != std::string::npos && (f < best || (f == best && ud.first.size() > best_len))) {
                best = f; best_id = ud.second; best_len = ud.first.size();
            }
        }
        if (best == std::string::npos) { encode_raw(text.substr(pos), out); break; }
        if (best > pos) encode_raw(text.substr(pos, best - pos), out);
        out.push_back(best_id);
        pos = best + best_len;
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode_text(const std::string &text) const {
    std::vector<int32_t> out;
    encode_raw(text, out);
    return out;
}

}  // namespace g4
