#include "tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "common/json.h"

namespace p40 {

static const char *kMeta = "\xE2\x96\x81";  // U+2581

static size_t utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 6) return 2;
    if ((c >> 4) == 14) return 3;
    if ((c >> 3) == 30) return 4;
    return 1;
}

Tokenizer::Tokenizer(const std::string &path) {
    common::Json t;
    try { t = common::Json::parse(common::read_file(path)); } catch (const std::exception &e) { throw std::runtime_error(path + ": " + e.what()); }
    const common::Json &m = t.at("model");
    if (m.at("type").string() != "Unigram") throw std::runtime_error(path + ": not a Unigram tokenizer");
    const common::Json &v = m.at("vocab");
    const double unk = m.at("unk_id").number();   // text the vocabulary does not cover becomes this token
    if (!(unk >= 0 && unk < (double)std::min<size_t>(v.size(), INT32_MAX)) || unk != std::floor(unk)) throw std::runtime_error(path + ": unk_id is not a token of the vocabulary");
    unk_id_ = (int32_t)unk;
    double min_score = 1e300;
    for (size_t i = 0; i < v.size(); i++) {
        pieces_.push_back(v[i][0].string());
        double s = v[i][1].number();
        scores_.push_back(s);
        if (s < min_score) min_score = s;
        ids_.emplace(pieces_.back(), (int32_t)i);  // first id wins, as HF's map insert order
        max_len_ = std::max(max_len_, pieces_.back().size());
    }
    unk_score_ = min_score - 10.0;  // K_UNK_PENALTY
    for (int b = 0; b < 256; b++) {
        char buf[8]; snprintf(buf, sizeof buf, "<0x%02X>", b);
        auto it = ids_.find(buf);
        byte_id_[b] = it == ids_.end() ? -1 : it->second;
    }
}

void Tokenizer::encode_word(const std::string &s, std::vector<int32_t> &out) const {
    const size_t n = s.size();
    struct Node { int32_t id = 0; double score = 0; long start = -1; };
    std::vector<Node> best(n + 1);
    size_t st = 0;
    while (st < n) {
        const double here = best[st].score;
        const size_t mblen = std::min(n - st, utf8_len((unsigned char)s[st]));
        bool single = false;
        for (size_t len = 1; len <= max_len_ && st + len <= n; len++) {
            auto it = ids_.find(s.substr(st, len));
            if (it == ids_.end()) continue;
            Node &t = best[st + len];
            double cand = scores_[it->second] + here;
            if (t.start < 0 || cand > t.score) { t.score = cand; t.start = (long)st; t.id = it->second; }
            if (len == mblen) single = true;
        }
        if (!single) {
            Node &t = best[st + mblen];
            double cand = unk_score_ + here;
            if (t.start < 0 || cand > t.score) { t.score = cand; t.start = (long)st; t.id = unk_id_; }
        }
        st += mblen;
    }
    // backtrack; consecutive unknowns are fused, then emitted as byte pieces
    struct Seg { size_t a, b; int32_t id; };
    std::vector<Seg> segs;
    for (size_t e = n; e > 0;) {
        const Node &nd = best[e];
        if (nd.start < 0) throw std::runtime_error("tokenizer: no path");
        size_t a = (size_t)nd.start;
        if (nd.id == unk_id_ && !segs.empty() && segs.back().id == unk_id_ && segs.back().a == e) segs.back().a = a;
        else segs.push_back({a, e, nd.id});
        e = a;
    }
    for (auto it = segs.rbegin(); it != segs.rend(); ++it) {
        if (it->id != unk_id_) { out.push_back(it->id); continue; }
        bool ok = true;
        for (size_t i = it->a; i < it->b; i++) if (byte_id_[(unsigned char)s[i]] < 0) ok = false;
        if (!ok) { out.push_back(unk_id_); continue; }
        for (size_t i = it->a; i < it->b; i++) out.push_back(byte_id_[(unsigned char)s[i]]);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string &text) const {
    // Prepend normalizer + Metaspace(prepend always, split): "▁" + text with ' ' -> "▁",
    // split before every "▁".
    std::string s = kMeta;
    for (char c : text) { if (c == ' ') s += kMeta; else s += c; }
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(kMeta, i + 3);
        if (j == std::string::npos) j = s.size();
        encode_word(s.substr(i, j - i), out);
        i = j;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids) const {
    std::string o;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int)pieces_.size()) continue;
        const std::string &p = pieces_[id];
        if (!p.empty() && p[0] == '\0') continue;  // special tokens skipped
        if (p.size() == 6 && p.compare(0, 3, "<0x") == 0 && p[5] == '>') {
            o += (char)std::stoi(p.substr(3, 2), nullptr, 16);
            continue;
        }
        for (size_t k = 0; k < p.size();) {
            if (p.compare(k, 3, kMeta) == 0) { o += ' '; k += 3; } else o += p[k++];
        }
    }
    if (!o.empty() && o[0] == ' ') o.erase(0, 1);
    return o;
}

}  // namespace p40
