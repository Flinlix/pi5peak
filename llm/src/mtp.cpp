#include "mtp.h"

#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

#include "model.h"
#include "weightfile.h"
#include "attention.h"
#include "threadpool.h"

namespace g4 {

namespace {
inline float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
inline uint16_t f2h(float f) { __fp16 v = (__fp16)f; uint16_t h; memcpy(&h, &v, 2); return h; }

struct StTensor { std::string dtype; std::vector<int64_t> shape; size_t off0 = 0, off1 = 0; };

// Minimal parser for the safetensors JSON header (flat object of objects).
std::map<std::string, StTensor> parse_header(const std::string &j) {
    std::map<std::string, StTensor> out;
    size_t i = 0;
    auto skip_ws = [&] { while (i < j.size() && isspace((unsigned char)j[i])) i++; };
    auto str = [&] {
        skip_ws();
        if (i >= j.size() || j[i] != '"') throw std::runtime_error("st: expected string");
        size_t e = j.find('"', i + 1);
        if (e == std::string::npos) throw std::runtime_error("st: unterminated string");
        std::string s = j.substr(i + 1, e - i - 1); i = e + 1; return s;
    };
    auto expect = [&](char c) { skip_ws(); if (i >= j.size() || j[i] != c) throw std::runtime_error(std::string("st: expected ") + c); i++; };
    auto num = [&] { skip_ws(); size_t e = i; while (e < j.size() && (isdigit((unsigned char)j[e]) || j[e] == '-')) e++; int64_t v = std::stoll(j.substr(i, e - i)); i = e; return v; };
    auto skip_value = [&] {  // skip any JSON value (for __metadata__)
        skip_ws(); int depth = 0; bool in_s = false;
        for (; i < j.size(); i++) {
            char c = j[i];
            if (in_s) { if (c == '\\') i++; else if (c == '"') in_s = false; continue; }
            if (c == '"') in_s = true; else if (c == '{' || c == '[') depth++; else if (c == '}' || c == ']') { if (--depth == 0) { i++; return; } }
            else if (depth == 0 && (c == ',')) return;
        }
    };
    expect('{');
    for (;;) {
        skip_ws();
        if (j[i] == '}') break;
        std::string name = str();
        expect(':');
        if (name == "__metadata__") { skip_value(); }
        else {
            StTensor t;
            expect('{');
            for (;;) {
                std::string k = str(); expect(':');
                if (k == "dtype") t.dtype = str();
                else if (k == "shape") {
                    expect('['); skip_ws();
                    while (i < j.size() && j[i] != ']') {
                        const int64_t d = num();
                        if (d < 0) throw std::runtime_error("st: negative dimension");
                        t.shape.push_back(d); skip_ws(); if (i < j.size() && j[i] == ',') i++; skip_ws();
                    }
                    expect(']');
                }
                else if (k == "data_offsets") {
                    expect('['); const int64_t a = num(); expect(','); const int64_t b = num(); expect(']');
                    if (a < 0 || b < a) throw std::runtime_error("st: bad data_offsets");
                    t.off0 = (size_t)a; t.off1 = (size_t)b;
                }
                else skip_value();
                skip_ws(); if (j[i] == ',') { i++; continue; } expect('}'); break;
            }
            out[name] = t;
        }
        skip_ws(); if (j[i] == ',') { i++; continue; }
        break;
    }
    return out;
}

void quantize_row_q8_0(const float *x, uint8_t *dst, int K) {
    for (int b = 0; b < K / 32; b++) {
        float amax = 0;
        for (int k = 0; k < 32; k++) amax = std::max(amax, fabsf(x[b * 32 + k]));
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        uint16_t h = f2h(d); memcpy(dst + b * 34, &h, 2);
        int8_t *q = (int8_t *)(dst + b * 34 + 2);
        for (int k = 0; k < 32; k++) q[k] = (int8_t)lrintf(x[b * 32 + k] * id);
    }
}

inline void rope_q(float *v, int hd, int nrot, int pos, double theta, int denom) {
    const int half = hd / 2;
    for (int i = 0; i < nrot; i++) {
        double a = pos * pow(theta, -2.0 * i / denom);
        float c = (float)cos(a), s = (float)sin(a);
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}
}  // namespace

Drafter::Drafter(const std::string &path, const Model &target) : target_(target) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 8) { close(fd); throw std::runtime_error("drafter: not a safetensors file: " + path); }
    const uint8_t *map = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
    struct Unmap { const uint8_t *m; size_t n; ~Unmap() { munmap((void *)m, n); } } unmap{map, (size_t)st.st_size};
    // sizes and offsets come from the file: the header and every tensor must lie inside it
    const size_t fsize = st.st_size;
    uint64_t hl; memcpy(&hl, map, 8);
    if (hl > fsize - 8) throw std::runtime_error("drafter: header longer than the file: " + path);
    auto hdr = parse_header(std::string((const char *)map + 8, hl));
    const uint8_t *data = map + 8 + hl;
    const size_t dsize = fsize - 8 - hl;
    auto get = [&](const std::string &n) -> const StTensor & {
        auto it = hdr.find(n);
        if (it == hdr.end()) throw std::runtime_error("drafter: missing tensor " + n);
        const StTensor &t = it->second;
        size_t es = t.dtype == "BF16" ? 2 : t.dtype == "I64" ? 8 : 0;
        if (es == 0) throw std::runtime_error("drafter: " + n + " has dtype " + t.dtype);
        size_t cnt = 1;
        for (int64_t d : t.shape) {
            if (d != 0 && cnt > ((size_t)1 << 40) / (size_t)d) throw std::runtime_error("drafter: " + n + ": shape too large");
            cnt *= (size_t)d;
        }
        if (t.off1 > dsize || t.off1 - t.off0 != cnt * es) throw std::runtime_error("drafter: " + n + " does not match its shape or lies outside the file");
        return t;
    };
    auto vecf = [&](const std::string &n) {
        auto &t = get(n);
        if (t.dtype != "BF16" || t.off1 == t.off0) throw std::runtime_error("drafter: " + n + " not a BF16 vector");
        size_t cnt = (t.off1 - t.off0) / 2;
        std::vector<float> v(cnt);
        const uint16_t *s = (const uint16_t *)(data + t.off0);
        for (size_t i = 0; i < cnt; i++) v[i] = bf2f(s[i]);
        return v;
    };
    auto mat = [&](const std::string &n) {
        auto &t = get(n);
        if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] < 1 || t.shape[0] > (1 << 20) || t.shape[1] < 32 || t.shape[1] % 32 || t.shape[1] > 65536)
            throw std::runtime_error("drafter: " + n + " not a BF16 matrix of whole Q8 blocks");
        int N = (int)t.shape[0], K = (int)t.shape[1];
        bufs_.emplace_back((size_t)N * K / 32 * 34);
        auto &buf = bufs_.back();
        std::vector<float> row(K);
        const uint16_t *s = (const uint16_t *)(data + t.off0);
        for (int r = 0; r < N; r++) {
            for (int k = 0; k < K; k++) row[k] = bf2f(s[(size_t)r * K + k]);
            quantize_row_q8_0(row.data(), buf.data() + (size_t)r * K / 32 * 34, K);
        }
        return Q8Mat{N, K, buf.data()};
    };
    bufs_.reserve(32);
    pre_ = mat("pre_projection.weight");
    post_ = mat("post_projection.weight");
    centroids_ = mat("masked_embedding.centroids.weight");
    embed_ = mat("model.embed_tokens.weight");
    {
        auto &t = get("masked_embedding.token_ordering");
        if (t.dtype != "I64" || t.shape.size() != 1 || t.shape[0] != (int64_t)centroids_.N * 128) throw std::runtime_error("drafter: token_ordering does not fit the centroids");
        ordering_.resize(t.shape[0]);
        const uint8_t *s = data + t.off0;
        for (size_t i = 0; i < ordering_.size(); i++) {
            int64_t v; memcpy(&v, s + i * 8, 8);
            if (v < 0 || v >= embed_.N) throw std::runtime_error("drafter: token_ordering names a token outside the embedding");
            ordering_[i] = (int32_t)v;
        }
    }
    norm_ = vecf("model.norm.weight");
    for (int i = 0; i < 4; i++) {
        std::string p = "model.layers." + std::to_string(i) + ".";
        Layer &L = L_[i];
        L.wq = mat(p + "self_attn.q_proj.weight");
        L.wo = mat(p + "self_attn.o_proj.weight");
        L.wgate = mat(p + "mlp.gate_proj.weight");
        L.wup = mat(p + "mlp.up_proj.weight");
        L.wdown = mat(p + "mlp.down_proj.weight");
        L.attn_norm = vecf(p + "input_layernorm.weight");
        L.q_norm = vecf(p + "self_attn.q_norm.weight");
        L.post_attn_norm = vecf(p + "post_attention_layernorm.weight");
        L.ffn_norm = vecf(p + "pre_feedforward_layernorm.weight");
        L.post_ffw_norm = vecf(p + "post_feedforward_layernorm.weight");
        L.scale = vecf(p + "layer_scalar")[0];
        L.hd = i == 3 ? 512 : 256;
    }
    init_scratch();
}

void Drafter::init_scratch() {
    const Model &target = target_;
    const int maxc = target.ctx() / kChunk + 2;
    part_o_.resize((size_t)maxc * 2048); part_ml_.resize((size_t)maxc * 16);
    tsc_.resize(kMaxOut); for (auto &v : tsc_) v.resize((size_t)(kChunk + 8) * 4);
    tbest_.resize(kMaxOut);
    rope_s_.resize(256); rope_f_.resize(256);
    x_.resize(3072); z_.resize(256); hn_.resize(256); q_.resize(2048); att_.resize(2048); tmp_.resize(256);
    g_.resize(2048); u_.resize(2048); sc_.resize(target.ctx() + 16); cl_.resize(2048); cand_.resize(64 * 128);
    aq_.resize(4096); ad_.resize(128); ad8_.resize(128);
    act_ = ActQ{aq_.data(), ad_.data(), ad8_.data()};
}

Drafter::~Drafter() = default;

static const char *kDMat[] = {"wq", "wo", "wgate", "wup", "wdown"};
static const char *kDVec[] = {"attn_norm", "q_norm", "post_attn_norm", "ffn_norm", "post_ffw_norm"};

bool Drafter::present(const WeightFile &w) { return w.has("mtp.pre"); }

void Drafter::save(WeightWriter &w) const {
    auto m = [&](const std::string &n, const Q8Mat &q) { w.add(n, q.data, q.row_bytes() * q.N, q.N, q.K); };
    m("mtp.pre", pre_); m("mtp.post", post_); m("mtp.centroids", centroids_); m("mtp.embed", embed_);
    w.add("mtp.ordering", ordering_.data(), ordering_.size() * 4, (int)ordering_.size());
    w.add("mtp.norm", norm_.data(), norm_.size() * 4, (int)norm_.size());
    for (int i = 0; i < 4; i++) {
        const Layer &L = L_[i];
        std::string p = "mtp." + std::to_string(i) + ".";
        const Q8Mat *ms[] = {&L.wq, &L.wo, &L.wgate, &L.wup, &L.wdown};
        for (int j = 0; j < 5; j++) m(p + kDMat[j], *ms[j]);
        const std::vector<float> *vs[] = {&L.attn_norm, &L.q_norm, &L.post_attn_norm, &L.ffn_norm, &L.post_ffw_norm};
        for (int j = 0; j < 5; j++) w.add(p + kDVec[j], vs[j]->data(), vs[j]->size() * 4, (int)vs[j]->size());
        w.add(p + "scale", &L.scale, 4, L.hd);
    }
}

Drafter::Drafter(const WeightFile &w, const Model &target) : target_(target) {
    auto m = [&](const std::string &n) { const Blob &b = w.get(n); return Q8Mat{b.meta[0], b.meta[1], b.data}; };
    auto v = [&](const std::string &n) { const Blob &b = w.get(n); const float *f = (const float *)b.data; return std::vector<float>(f, f + b.size / 4); };
    pre_ = m("mtp.pre"); post_ = m("mtp.post"); centroids_ = m("mtp.centroids"); embed_ = m("mtp.embed");
    { const Blob &b = w.get("mtp.ordering"); const int32_t *o = (const int32_t *)b.data; ordering_.assign(o, o + b.size / 4); }
    norm_ = v("mtp.norm");
    for (int i = 0; i < 4; i++) {
        Layer &L = L_[i];
        std::string p = "mtp." + std::to_string(i) + ".";
        Q8Mat *ms[] = {&L.wq, &L.wo, &L.wgate, &L.wup, &L.wdown};
        for (int j = 0; j < 5; j++) *ms[j] = m(p + kDMat[j]);
        std::vector<float> *vs[] = {&L.attn_norm, &L.q_norm, &L.post_attn_norm, &L.ffn_norm, &L.post_ffw_norm};
        for (int j = 0; j < 5; j++) *vs[j] = v(p + kDVec[j]);
        const Blob &sb = w.get(p + "scale");
        L.scale = *(const float *)sb.data; L.hd = sb.meta[0];
    }
    init_scratch();
}

int32_t Drafter::step(int32_t t, const float *h, int pos0, float *h_out, float *conf,
                      std::vector<std::pair<float, int32_t>> *topk, int k) {
    const float eps = 1e-6f;
    ThreadPool *pool = pool_;
    const int nth = pool ? nth_ : 1;
    // rope tables for pos0 (same for all heads and layers of a type)
    for (int i = 0; i < 128; i++) { double a = pos0 * pow(1e4, -2.0 * i / 256); rope_s_[i] = (float)cos(a); rope_s_[128 + i] = (float)sin(a); }
    for (int i = 0; i < 64; i++) { double a = pos0 * pow(1e6, -2.0 * i / 512); rope_f_[i] = (float)cos(a); rope_f_[128 + i] = (float)sin(a); }
    // 64 of 2048 clusters: +3% acceptance over 32 (0011); G4_DRAFT_CLUSTERS (1..64) is the
    // research knob behind that measurement
    static const int NC = getenv("G4_DRAFT_CLUSTERS") ? std::max(1, std::min(64, atoi(getenv("G4_DRAFT_CLUSTERS")))) : 64;
    int top[64];
    int32_t result = 0;
    auto body = [&](int tid, int nth) {
        auto bar = [&] { if (pool && nth > 1) pool->barrier(); };
        auto rows = [&](int n, int &a, int &b) { a = (int)((int64_t)n * tid / nth); b = (int)((int64_t)n * (tid + 1) / nth); };
        int ra, rb;
        if (tid == 0) {
            // input: [target_embed(t) * sqrt(1536), h]
            const Q8Mat &te = target_.tok_embd();
            dequant_row_q8_0(te.data + te.row_bytes() * t, x_.data(), kEmbd);
            const float es = sqrtf((float)kEmbd);
            for (int i = 0; i < kEmbd; i++) x_[i] *= es;
            memcpy(x_.data() + kEmbd, h, kEmbd * sizeof(float));
            quantize_act(x_.data(), 3072, act_);
        }
        bar();
        rows(256, ra, rb); gemv_q8(pre_, act_, z_.data(), ra, rb);
        bar();
        for (int li = 0; li < 4; li++) {
            Layer &L = L_[li];
            const int hd = L.hd, nh = 4;
            const bool full = li == 3;
            if (tid == 0) {
                rmsnorm(z_.data(), L.attn_norm.data(), hn_.data(), 256, eps);
                quantize_act(hn_.data(), 256, act_);
            }
            bar();
            rows(nh * hd, ra, rb); gemv_q8(L.wq, act_, q_.data(), ra, rb);
            bar();
            if (tid < nh) {
                for (int hh = tid; hh < nh; hh += nth) {
                    float *q = q_.data() + hh * hd;
                    rmsnorm(q, L.q_norm.data(), q, hd, eps);
                    const float *cs = full ? rope_f_.data() : rope_s_.data();
                    const int nrot = full ? 64 : 128, half = hd / 2;
                    for (int i = 0; i < nrot; i++) {
                        float x0 = q[i], x1 = q[i + half], c = cs[i], sn = cs[128 + i];
                        q[i] = x0 * c - x1 * sn; q[i + half] = x0 * sn + x1 * c;
                    }
                }
            }
            bar();
            // attention over the target's KV [j0, pos0), chunks spread over threads
            const int src = full ? 14 : 13;
            const uint16_t *Kc = target_.kv_k(src), *Vc = target_.kv_v(src);
            const int j0 = full ? 0 : std::max(0, pos0 - (kSwa - 1));
            const int p = pos0 - 1;  // last visible position
            if (p < j0) {
                if (tid == 0) memset(att_.data(), 0, nh * hd * sizeof(float));
            } else {
                const int nc = p / kChunk - j0 / kChunk + 1;
                for (int c = tid; c < nc; c += nth) {
                    int base = (j0 / kChunk + c) * kChunk;
                    int ja = std::max(j0, base), jb = std::min(p + 1, base + kChunk);
                    attn_chunk<4>(q_.data(), Kc, Vc, hd, ja, jb, tsc_[tid].data(), part_o_.data() + (size_t)c * 2048, part_ml_.data() + c * 16);
                }
                bar();
                if (tid == 0) attn_merge<4>(nc, part_o_.data(), part_ml_.data(), hd, 2048, att_.data());
            }
            bar();
            if (tid == 0) quantize_act(att_.data(), nh * hd, act_);
            bar();
            rows(256, ra, rb); gemv_q8(L.wo, act_, tmp_.data(), ra, rb);
            bar();
            if (tid == 0) {
                rmsnorm(tmp_.data(), L.post_attn_norm.data(), tmp_.data(), 256, eps);
                for (int i = 0; i < 256; i++) z_[i] += tmp_[i];
                rmsnorm(z_.data(), L.ffn_norm.data(), hn_.data(), 256, eps);
                quantize_act(hn_.data(), 256, act_);
            }
            bar();
            rows(2048 / 4, ra, rb); ra *= 4; rb *= 4;
            gemv_q8(L.wgate, act_, g_.data(), ra, rb);
            gemv_q8(L.wup, act_, u_.data(), ra, rb);
            gelu_tanh_mul(g_.data() + ra, u_.data() + ra, g_.data() + ra, rb - ra);
            bar();
            if (tid == 0) quantize_act(g_.data(), 2048, act_);
            bar();
            rows(256, ra, rb); gemv_q8(L.wdown, act_, tmp_.data(), ra, rb);
            bar();
            if (tid == 0) {
                rmsnorm(tmp_.data(), L.post_ffw_norm.data(), tmp_.data(), 256, eps);
                for (int i = 0; i < 256; i++) z_[i] = (z_[i] + tmp_[i]) * L.scale;
            }
            bar();
        }
        if (tid == 0) {
            rmsnorm(z_.data(), norm_.data(), hn_.data(), 256, eps);
            quantize_act(hn_.data(), 256, act_);
        }
        bar();
        rows(kEmbd, ra, rb); gemv_q8(post_, act_, h_out, ra, rb);
        rows(2048, ra, rb); gemv_q8(centroids_, act_, cl_.data(), ra, rb);
        bar();
        // centroid head: best NC (default 64) clusters of 128 tokens, exact logits within them
        if (tid == 0) {
            std::vector<int> idx(2048);
            for (int i = 0; i < 2048; i++) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) { return cl_[a] > cl_[b]; });
            for (int c = 0; c < NC; c++) top[c] = idx[c];
        }
        bar();
        rows(NC * 128, ra, rb);
        float best = -INFINITY; int32_t bt = 0;
        for (int k = ra; k < rb; k++) {
            int32_t tok = ordering_[(size_t)top[k / 128] * 128 + k % 128];
            float v = dot_q8_row(embed_.data + embed_.row_bytes() * tok, act_, 256);
            cand_[k] = v;
            if (v > best) { best = v; bt = tok; }
        }
        tbest_[tid] = {best, bt};
        bar();
        if (tid == 0) {
            float b = -INFINITY;
            for (int i = 0; i < nth; i++) if (tbest_[i].first > b) { b = tbest_[i].first; result = tbest_[i].second; }
            if (conf || (topk && k > 0)) {
                const int nc = NC * 128;
                for (int c = 0; c < nc; c++) cand_[c] -= b;
                vec_exp_inplace(cand_.data(), nc);
                float sum = 0; for (int c = 0; c < nc; c++) sum += cand_[c];
                if (conf) *conf = 1.f / sum;
                if (topk && k > 0) {
                    const int kk = std::min(k, nc);
                    std::vector<int> idx(nc);
                    for (int c = 0; c < nc; c++) idx[c] = c;
                    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b2) { return cand_[a] > cand_[b2]; });
                    topk->clear();
                    for (int c = 0; c < kk; c++)
                        topk->push_back({cand_[idx[c]] / sum, ordering_[(size_t)top[idx[c] / 128] * 128 + idx[c] % 128]});
                }
            }
        }
    };
    if (pool && nth > 1) pool->run(nth, body);
    else body(0, 1);
    return result;
}

}  // namespace g4
