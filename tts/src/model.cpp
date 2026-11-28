#include "model.h"

#include <arm_neon.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "safetensors.h"
#include "threadpool.h"

namespace p40 {

// ---------------------------------------------------------------- small ops

static inline float dot(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void layernorm(const float *x, int n, const float *w, const float *b, float eps, float *y) {
    float32x4_t s = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 4) s = vaddq_f32(s, vld1q_f32(x + i));
    const float mean = vaddvq_f32(s) / n;
    const float32x4_t m = vdupq_n_f32(mean);
    float32x4_t v = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 4) { float32x4_t d = vsubq_f32(vld1q_f32(x + i), m); v = vfmaq_f32(v, d, d); }
    const float inv = 1.f / std::sqrt(vaddvq_f32(v) / n + eps);
    const float32x4_t iv = vdupq_n_f32(inv);
    for (int i = 0; i < n; i += 4) {
        float32x4_t h = vmulq_f32(vsubq_f32(vld1q_f32(x + i), m), iv);
        if (w) h = vfmaq_f32(vld1q_f32(b + i), h, vld1q_f32(w + i));
        vst1q_f32(y + i, h);
    }
}

// Interleaved-pair RoPE. The angles of a position, cs = [cos 32][sin 32], are made once for all
// layers and for q and k; inv_freq once (the same expressions as when each call made them).
static const float *rope_inv_freq() {
    static const std::vector<float> f = [] {
        std::vector<float> v(32);
        for (int i = 0; i < 32; i++) v[i] = 1.f / std::pow(10000.f, (float)i / 32.f);
        return v;
    }();
    return f.data();
}
static void rope_angles(long pos0, int T, float *cs /*[T][64]*/) {
    const float *inv_freq = rope_inv_freq();
    for (int t = 0; t < T; t++)
        for (int i = 0; i < 32; i++) {
            float ang = (float)(pos0 + t) * inv_freq[i];
            cs[t * 64 + i] = std::cos(ang); cs[t * 64 + 32 + i] = std::sin(ang);
        }
}
// one [8][64] row
static void rope(float *v, const float *cs) {
    const float *c = cs, *s = cs + 32;
    for (int h = 0; h < kHeads; h++) {
        float *p = v + h * kHeadDim;
        for (int i = 0; i < 32; i++) {
            float a = p[2 * i], b = p[2 * i + 1];
            p[2 * i] = a * c[i] - b * s[i];
            p[2 * i + 1] = a * s[i] + b * c[i];
        }
    }
}

// One head: softmax(q K^T / 8) V over n rows given by rowk(j)/rowv(j) (pointers to the head's 64 values).
template <class RK, class RV>
static void attend_head(const float *q, int n, RK rowk, RV rowv, float *o, float *sc) {
    float mx = -INFINITY;
    for (int j = 0; j < n; j++) { sc[j] = dot(q, rowk(j), kHeadDim) * 0.125f; mx = std::max(mx, sc[j]); }
    float sum = 0;
    for (int j = 0; j < n; j++) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
    const float inv = 1.f / sum;
    float32x4_t acc[16];
    for (int d = 0; d < 16; d++) acc[d] = vdupq_n_f32(0);
    for (int j = 0; j < n; j++) {
        const float *v = rowv(j);
        float32x4_t p = vdupq_n_f32(sc[j] * inv);
        for (int d = 0; d < 16; d++) acc[d] = vfmaq_f32(acc[d], p, vld1q_f32(v + d * 4));
    }
    for (int d = 0; d < 16; d++) vst1q_f32(o + d * 4, acc[d]);
}

// ---------------------------------------------------------------- Lin

void Lin::set(const std::vector<float> &W, int n, int k, const float *bias, bool quant) {
    N = n; K = k; q8 = quant;
    if (W.size() != (size_t)n * k) throw std::runtime_error("Lin: size mismatch");
    if (q8) q.quantize(W.data(), n, k); else f.pack(W.data(), n, k);
    if (bias) b.assign(bias, bias + n); else b.clear();
}

void Lin::apply(const float *x, int M, float *y, const Ctx &c) const {
    if (q8) {
        thread_local Q8Act a;
        a.quantize(x, M, K);
        gemm_q8(a, q, y, c.pool, c.n());
        if (!b.empty()) for (int m = 0; m < M; m++) for (int o = 0; o < N; o++) y[(size_t)m * N + o] += b[o];
    } else {
        sgemm(x, M, f, b.empty() ? nullptr : b.data(), y, c.pool, c.n());
    }
}

// ---------------------------------------------------------------- weights

static std::vector<float> need(const SafeTensors &st, const std::string &name, size_t n) { return st.f32(name, n); }

static ConvW load_conv(const SafeTensors &st, const std::string &p, int cout, int cin, int k) {
    ConvW c; c.cout = cout; c.cin = cin; c.k = k;
    auto w = need(st, p + ".weight", (size_t)cout * cin * k);   // torch [cout][cin][k]
    c.b = need(st, p + ".bias", cout);
    std::vector<float> r((size_t)cout * k * cin);                // -> [cout][k][cin]
    for (int o = 0; o < cout; o++) for (int i = 0; i < cin; i++) for (int j = 0; j < k; j++)
        r[((size_t)o * k + j) * cin + i] = w[((size_t)o * cin + i) * k + j];
    if (cout >= 16) c.p.pack(r.data(), cout, k * cin); else c.w_raw = r;
    return c;
}

static ConvTrW load_convtr(const SafeTensors &st, const std::string &p, int cin, int cout, int k, int s) {
    ConvTrW c; c.cout = cout; c.cin = cin; c.k = k; c.s = s;
    auto w = need(st, p + ".weight", (size_t)cin * cout * k);   // torch [cin][cout][k]
    c.b = need(st, p + ".bias", cout);
    std::vector<float> r((size_t)k * cout * cin);                // -> [(j, o)][cin]
    for (int i = 0; i < cin; i++) for (int o = 0; o < cout; o++) for (int j = 0; j < k; j++)
        r[((size_t)j * cout + o) * cin + i] = w[((size_t)i * cout + o) * k + j];
    c.p.pack(r.data(), k * cout, cin);
    return c;
}

void Weights::load(const SafeTensors &st, float dd, bool q8) {
    flow_q8 = q8; duration_delta = dd;
    const float duration_delta_ = dd; const bool flow_q8_ = q8;
    const std::string F = "flow_lm.";
    const std::string C = F + "condition_provider.conditioners.";
    text_emb = need(st, C + "transcript_in_segment.embed.weight", 4001 * 512);
    input_linear = need(st, F + "input_linear.weight", 512 * 32);
    bos = need(st, F + "bos_emb", 32);
    emb_mean = need(st, F + "emb_mean", 32);
    emb_std = need(st, F + "emb_std", 32);
    spk_proj = need(st, C + "speaker_wavs.output_proj.weight", 512 * 512);
    {
        auto E = need(st, C + "num_speakers.embed.weight", 32 * 16);
        auto W = need(st, C + "num_speakers.output_proj.weight", 512 * 16);
        auto Wd = need(st, C + "duration_delta.output_proj.weight", 512 * 128);
        float e[128];
        float p = 1000.f * duration_delta_;
        for (int i = 0; i < 64; i++) {
            float ph = p / std::pow(10000.f, (float)i / 63.f);
            e[i] = std::cos(ph); e[64 + i] = std::sin(ph);
        }
        cond.assign(512, 0.f);
        for (int o = 0; o < 512; o++) cond[o] = dot(&W[o * 16], &E[1 * 16], 16) + dot(&Wd[o * 128], e, 128);
    }
    flow_layers = 0;
    while (flow_layers < kMaxFlowLayers && st.has(F + "transformer.layers." + std::to_string(flow_layers) + ".norm1.weight")) flow_layers++;
    if (flow_layers == 0 || st.has(F + "transformer.layers." + std::to_string(flow_layers) + ".norm1.weight"))
        throw std::runtime_error("checkpoint: the flow LM has " + std::string(flow_layers ? "more than 9" : "no") + " layers (Phonon 40m has 9, 31M 6)");
    for (int l = 0; l < flow_layers; l++) {
        std::string p = F + "transformer.layers." + std::to_string(l) + ".";
        FlowLayerW &L_ = L[l];
        L_.n1w = need(st, p + "norm1.weight", 512); L_.n1b = need(st, p + "norm1.bias", 512);
        L_.n2w = need(st, p + "norm2.weight", 512); L_.n2b = need(st, p + "norm2.bias", 512);
        L_.in_proj.set(need(st, p + "self_attn.in_proj.weight", 1536 * 512), 1536, 512, nullptr, flow_q8_);
        L_.out_proj.set(need(st, p + "self_attn.out_proj.weight", 512 * 512), 512, 512, nullptr, flow_q8_);
        L_.lin1.set(need(st, p + "linear1.weight", 2048 * 512), 2048, 512, nullptr, flow_q8_);
        L_.lin2.set(need(st, p + "linear2.weight", 512 * 2048), 512, 2048, nullptr, flow_q8_);
    }
    out_norm_w = need(st, F + "out_norm.weight", 512);
    out_norm_b = need(st, F + "out_norm.bias", 512);
    out_eos_w = need(st, F + "out_eos.weight", 512);
    out_eos_b = need(st, F + "out_eos.bias", 1)[0];
    // flow head
    const std::string N = F + "flow_net.";
    {
        float te[2][512];
        for (int j = 0; j < 2; j++) {
            std::string p = N + "time_embed." + std::to_string(j) + ".";
            auto fr = need(st, p + "freqs", 128);
            auto w0 = need(st, p + "mlp.0.weight", 512 * 256), b0 = need(st, p + "mlp.0.bias", 512);
            auto w2 = need(st, p + "mlp.2.weight", 512 * 512), b2 = need(st, p + "mlp.2.bias", 512);
            auto al = need(st, p + "mlp.3.alpha", 512);
            float tau = j == 0 ? 0.f : 1.f;  // s = 0, t = 1
            float e[256], u0[512], u[512];
            for (int i = 0; i < 128; i++) { float a = tau * fr[i]; e[i] = std::cos(a); e[128 + i] = std::sin(a); }
            for (int o = 0; o < 512; o++) { float v = dot(&w0[o * 256], e, 256) + b0[o]; u0[o] = v / (1.f + std::exp(-v)); }
            double ms = 0;
            for (int o = 0; o < 512; o++) { u[o] = dot(&w2[o * 512], u0, 512) + b2[o]; ms += (double)u[o] * u[o]; }
            float inv = 1.f / std::sqrt((float)(ms / 512) + 1e-5f);
            for (int o = 0; o < 512; o++) te[j][o] = u[o] * al[o] * inv;
        }
        t_emb.resize(512);
        for (int o = 0; o < 512; o++) t_emb[o] = (te[0][o] + te[1][o]) / 2.f;
    }
    cond_embed.set(need(st, N + "cond_embed.weight", 512 * 512).data(), 512, 512);
    cond_embed_b = need(st, N + "cond_embed.bias", 512);
    in_proj.set(need(st, N + "input_proj.weight", 512 * 32).data(), 512, 32);
    in_proj_b = need(st, N + "input_proj.bias", 512);
    std::vector<float> ada, adab;
    for (int j = 0; j < kHeadBlocks; j++) {
        std::string p = N + "res_blocks." + std::to_string(j) + ".";
        ln_w[j] = need(st, p + "in_ln.weight", 512); ln_b[j] = need(st, p + "in_ln.bias", 512);
        mlp0[j].set(need(st, p + "mlp.0.weight", 512 * 512).data(), 512, 512); mlp0_b[j] = need(st, p + "mlp.0.bias", 512);
        mlp2[j].set(need(st, p + "mlp.2.weight", 512 * 512).data(), 512, 512); mlp2_b[j] = need(st, p + "mlp.2.bias", 512);
        auto a = need(st, p + "adaLN_modulation.1.weight", 1536 * 512), ab = need(st, p + "adaLN_modulation.1.bias", 1536);
        ada.insert(ada.end(), a.begin(), a.end()); adab.insert(adab.end(), ab.begin(), ab.end());
    }
    {
        auto a = need(st, N + "final_layer.adaLN_modulation.1.weight", 1024 * 512), ab = need(st, N + "final_layer.adaLN_modulation.1.bias", 1024);
        ada.insert(ada.end(), a.begin(), a.end()); adab.insert(adab.end(), ab.begin(), ab.end());
    }
    ada_all.set(ada.data(), kHeadBlocks * 1536 + 1024, 512);
    ada_all_b = adab;
    final_lin.set(need(st, N + "final_layer.linear.weight", 32 * 512).data(), 32, 512);
    final_b = need(st, N + "final_layer.linear.bias", 32);
    // Mimi
    q_proj = need(st, "mimi.quantizer.output_proj.weight", 512 * 32);
    upsample = need(st, "mimi.upsample.convtr.convtr.weight", 512 * 32);
    for (int l = 0; l < kMimiLayers; l++) {
        std::string p = "mimi.decoder_transformer.transformer.layers." + std::to_string(l) + ".";
        MimiLayerW &M_ = M[l];
        M_.n1w = need(st, p + "norm1.weight", 512); M_.n1b = need(st, p + "norm1.bias", 512);
        M_.n2w = need(st, p + "norm2.weight", 512); M_.n2b = need(st, p + "norm2.bias", 512);
        M_.ls1 = need(st, p + "layer_scale_1.scale", 512); M_.ls2 = need(st, p + "layer_scale_2.scale", 512);
        M_.in_proj.set(need(st, p + "self_attn.in_proj.weight", 1536 * 512), 1536, 512, nullptr, false);
        M_.out_proj.set(need(st, p + "self_attn.out_proj.weight", 512 * 512), 512, 512, nullptr, false);
        M_.lin1.set(need(st, p + "linear1.weight", 2048 * 512), 2048, 512, nullptr, false);
        M_.lin2.set(need(st, p + "linear2.weight", 512 * 2048), 512, 2048, nullptr, false);
    }
    const std::string D = "mimi.decoder.model.";
    c0 = load_conv(st, D + "0.conv", 512, 512, 7);
    up1 = load_convtr(st, D + "2.convtr", 512, 256, 12, 6);
    r1a = load_conv(st, D + "3.block.1.conv", 128, 256, 3);
    r1b = load_conv(st, D + "3.block.3.conv", 256, 128, 1);
    up2 = load_convtr(st, D + "5.convtr", 256, 128, 10, 5);
    r2a = load_conv(st, D + "6.block.1.conv", 64, 128, 3);
    r2b = load_conv(st, D + "6.block.3.conv", 128, 64, 1);
    up3 = load_convtr(st, D + "8.convtr", 128, 64, 8, 4);
    r3a = load_conv(st, D + "9.block.1.conv", 32, 64, 3);
    r3b = load_conv(st, D + "9.block.3.conv", 64, 32, 1);
    cout = load_conv(st, D + "11.conv", 1, 64, 3);
}

void Weights::mimi_to_bf16() {
    for (auto &M_ : M) for (Lin *l : {&M_.in_proj, &M_.out_proj, &M_.lin1, &M_.lin2}) l->f.to_bf16();
    c0.p.to_bf16();
    up1.p.to_bf16();
}

// ---------------------------------------------------------------- weight file

namespace {
constexpr uint32_t kMagic = 0x57303450;  // "P40W"
constexpr uint32_t kVersion = 2;   // 2: the flow layer count and the source checkpoint follow the magic
struct Writer {
    FILE *f;
    void raw(const void *p, size_t n) {
        if (n && fwrite(p, 1, n, f) != n) throw std::runtime_error(std::string("weight file: write failed: ") + strerror(errno));
    }
    void i(int &v) { raw(&v, 4); }
    void fl(float &v) { raw(&v, 4); }
    void b(bool &v) { uint8_t x = v; raw(&x, 1); }
    template <class T> void vec(std::vector<T> &v) { uint64_t n = v.size(); raw(&n, 8); raw(v.data(), n * sizeof(T)); }
};
struct Reader {
    FILE *f;
    void raw(void *p, size_t n) { if (n && fread(p, 1, n, f) != n) throw std::runtime_error("weight file: truncated"); }
    void i(int &v) { raw(&v, 4); }
    void fl(float &v) { raw(&v, 4); }
    void b(bool &v) { uint8_t x; raw(&x, 1); v = x; }
    template <class T> void vec(std::vector<T> &v) {
        uint64_t n; raw(&n, 8);
        if (n > (1ull << 31)) throw std::runtime_error("weight file: corrupt length");
        v.resize(n); raw(v.data(), n * sizeof(T));
    }
};
template <class Ar> void ser(Ar &ar, PackedF32 &p) { ar.i(p.N); ar.i(p.K); ar.vec(p.p); }
template <class Ar> void ser(Ar &ar, F16Mat &m) { ar.i(m.N); ar.i(m.K); ar.vec(m.w); }
template <class Ar> void ser(Ar &ar, Q8Mat &m) { ar.i(m.N); ar.i(m.K); ar.vec(m.g); }
template <class Ar> void ser(Ar &ar, Lin &l) { ar.i(l.N); ar.i(l.K); ar.b(l.q8); ser(ar, l.f); ser(ar, l.q); ar.vec(l.b); }
template <class Ar> void ser(Ar &ar, ConvW &c) { ar.i(c.cout); ar.i(c.cin); ar.i(c.k); ser(ar, c.p); ar.vec(c.b); ar.vec(c.w_raw); }
template <class Ar> void ser(Ar &ar, ConvTrW &c) { ar.i(c.cout); ar.i(c.cin); ar.i(c.k); ar.i(c.s); ser(ar, c.p); ar.vec(c.b); }
}  // namespace

template <class Ar> void Weights::serialize(Ar &ar) {
    ar.b(flow_q8); ar.fl(duration_delta);
    ar.vec(text_emb); ar.vec(input_linear); ar.vec(bos); ar.vec(emb_mean); ar.vec(emb_std); ar.vec(spk_proj); ar.vec(cond);
    for (int l = 0; l < flow_layers; l++) { FlowLayerW &L_ = L[l]; ar.vec(L_.n1w); ar.vec(L_.n1b); ar.vec(L_.n2w); ar.vec(L_.n2b); ser(ar, L_.in_proj); ser(ar, L_.out_proj); ser(ar, L_.lin1); ser(ar, L_.lin2); }
    ar.vec(out_norm_w); ar.vec(out_norm_b); ar.vec(out_eos_w); ar.fl(out_eos_b);
    ar.vec(t_emb);
    ser(ar, cond_embed); ser(ar, in_proj); ser(ar, ada_all); ser(ar, final_lin);
    for (int j = 0; j < kHeadBlocks; j++) { ser(ar, mlp0[j]); ser(ar, mlp2[j]); ar.vec(mlp0_b[j]); ar.vec(mlp2_b[j]); ar.vec(ln_w[j]); ar.vec(ln_b[j]); }
    ar.vec(cond_embed_b); ar.vec(in_proj_b); ar.vec(ada_all_b); ar.vec(final_b);
    ar.vec(q_proj); ar.vec(upsample);
    for (auto &M_ : M) {
        ar.vec(M_.n1w); ar.vec(M_.n1b); ar.vec(M_.n2w); ar.vec(M_.n2b); ar.vec(M_.ls1); ar.vec(M_.ls2);
        ser(ar, M_.in_proj); ser(ar, M_.out_proj); ser(ar, M_.lin1); ser(ar, M_.lin2);
    }
    ser(ar, c0); ser(ar, r1a); ser(ar, r1b); ser(ar, r2a); ser(ar, r2b); ser(ar, r3a); ser(ar, r3b); ser(ar, cout);
    ser(ar, up1); ser(ar, up2); ser(ar, up3);
}

void Weights::save(const std::string &path) const {
    std::string tmp = path + ".tmp";
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + tmp + ": " + strerror(errno));
    // The caller goes on without the file when this throws (a full disk, say) and the next start
    // tries again, so a failure closes the file and removes the partial one, which is as large
    // as the weights.
    try {
        Writer w{f};
        uint32_t hdr[4] = {kMagic, kVersion, (uint32_t)flow_layers, 0};
        w.raw(hdr, 16);
        uint64_t src[2] = {source_size, source_hash};
        w.raw(src, 16);
        const_cast<Weights *>(this)->serialize(w);
    } catch (...) {
        fclose(f);
        remove(tmp.c_str());
        throw;
    }
    if (fclose(f) != 0) {
        std::string why = strerror(errno);
        remove(tmp.c_str());
        throw std::runtime_error("weight file: close failed: " + why);
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        std::string why = strerror(errno);
        remove(tmp.c_str());
        throw std::runtime_error("cannot rename " + tmp + ": " + why);
    }
}

void Weights::load_file(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    Reader r{f};
    uint32_t hdr[2];
    try {
        r.raw(hdr, 8);
        if (hdr[0] != kMagic || hdr[1] != kVersion) throw std::runtime_error("not a p40 weight file of version " + std::to_string(kVersion));
        uint32_t n[2]; r.raw(n, 8);
        if (n[0] < 1 || n[0] > (uint32_t)kMaxFlowLayers) throw std::runtime_error("bad flow layer count " + std::to_string(n[0]));
        flow_layers = (int)n[0];
        uint64_t src[2]; r.raw(src, 16);
        source_size = src[0]; source_hash = src[1];
        serialize(r);
        char extra;
        if (fread(&extra, 1, 1, f) == 1) throw std::runtime_error("trailing data");
    } catch (const std::exception &e) {
        fclose(f);
        throw std::runtime_error(path + ": " + e.what());
    }
    fclose(f);
}

// ---------------------------------------------------------------- flow LM

void FlowState::reserve(int n, int layers) {
    if (n <= cap) return;
    const size_t per = (size_t)n * kD;
    std::unique_ptr<float[]> m(new float[per * 2 * layers]);   // not initialized
    for (int l = 0; l < layers; l++) {
        float *k = m.get() + per * 2 * l, *v = k + per;
        if (len > 0) { memcpy(k, K[l], (size_t)len * kD * 4); memcpy(v, V[l], (size_t)len * kD * 4); }
        K[l] = k; V[l] = v;
    }
    mem_ = std::move(m);
    cap = n;
}

void FlowLM::forward(FlowState &st, const float *xin, int T, float *out) const {
    st.reserve(st.len + T, w_.flow_layers);
    std::vector<float> x(xin, xin + (size_t)T * kD), h((size_t)T * kD), qkv((size_t)T * 3 * kD), a((size_t)T * kD), f((size_t)T * kFF);
    std::vector<float> cs((size_t)T * 64);
    rope_angles(st.len, T, cs.data());
    for (int l = 0; l < w_.flow_layers; l++) {
        const FlowLayerW &L = w_.L[l];
        for (int t = 0; t < T; t++) layernorm(&x[t * kD], kD, L.n1w.data(), L.n1b.data(), 1e-5f, &h[t * kD]);
        L.in_proj.apply(h.data(), T, qkv.data(), c_);
        for (int t = 0; t < T; t++) {
            float *q = &qkv[(size_t)t * 3 * kD], *k = q + kD, *v = q + 2 * kD;
            long pos = st.len + t;
            rope(q, &cs[(size_t)t * 64]); rope(k, &cs[(size_t)t * 64]);
            memcpy(st.K[l] + pos * kD, k, kD * 4);
            memcpy(st.V[l] + pos * kD, v, kD * 4);
        }
        const float *Kp = st.K[l], *Vp = st.V[l];
        const int base = st.len;
        // head by head: a thread takes whole heads (all their rows) where it can, so one head's
        // keys and values (L x 64 each) stay in its cache across the rows
        auto job = [&](int tid, int nth) {
            std::vector<float> sc(base + T);
            int t0, t1;
            ThreadPool::split(T * kHeads, tid, nth, 1, t0, t1);
            for (int task = t0; task < t1; task++) {
                int hh = task / T, t = task % T;
                attend_head(&qkv[(size_t)t * 3 * kD + hh * kHeadDim], base + t + 1,
                            [&](int j) { return Kp + (size_t)j * kD + hh * kHeadDim; },
                            [&](int j) { return Vp + (size_t)j * kD + hh * kHeadDim; },
                            &a[(size_t)t * kD + hh * kHeadDim], sc.data());
            }
        };
        if (c_.pool) c_.pool->run(c_.n(), job); else job(0, 1);
        L.out_proj.apply(a.data(), T, h.data(), c_);
        for (size_t i = 0; i < x.size(); i++) x[i] += h[i];
        for (int t = 0; t < T; t++) layernorm(&x[t * kD], kD, L.n2w.data(), L.n2b.data(), 1e-5f, &h[t * kD]);
        L.lin1.apply(h.data(), T, f.data(), c_);
        gelu_erf_inplace(f.data(), f.size());
        L.lin2.apply(f.data(), T, h.data(), c_);
        for (size_t i = 0; i < x.size(); i++) x[i] += h[i];
    }
    st.len += T;
    if (out) layernorm(&x[(size_t)(T - 1) * kD], kD, w_.out_norm_w.data(), w_.out_norm_b.data(), 1e-5f, out);
}

void FlowLM::prime_voice(FlowState &st, const float *sw) const {
    std::vector<float> rows((size_t)kVoiceRows * kD), col(kD);
    for (int t = 0; t < kVoiceRows; t++) {
        for (int c = 0; c < kD; c++) col[c] = sw[(size_t)c * kVoiceRows + t];
        for (int o = 0; o < kD; o++) rows[(size_t)t * kD + o] = dot(col.data(), &w_.spk_proj[(size_t)o * kD], kD);
    }
    forward(st, rows.data(), kVoiceRows, nullptr);
}

void FlowLM::prefill_text(FlowState &st, const std::vector<int32_t> &ids) const {
    if (ids.empty()) return;
    std::vector<float> rows(ids.size() * kD);
    for (size_t i = 0; i < ids.size(); i++) {
        if (ids[i] < 0 || ids[i] >= 4001) throw std::runtime_error("token id out of range");
        memcpy(&rows[i * kD], &w_.text_emb[(size_t)ids[i] * kD], kD * 4);
    }
    forward(st, rows.data(), (int)ids.size(), nullptr);
}

void FlowLM::frame_input(const float *latent, float *x) const {
    const float *l = latent ? latent : w_.bos.data();
    for (int o = 0; o < kD; o++) x[o] = dot(l, &w_.input_linear[o * kLatent], kLatent) + w_.cond[o];
}

void FlowLM::step(FlowState &st, const float *latent, float *h) const {
    float x[kD];
    frame_input(latent, x);
    forward(st, x, 1, h);
}

void FlowLM::prefill_text_frames(FlowState &st, const int32_t *ids, int n_ids, const float *latents, int n_frames, float *h) const {
    if (n_ids + n_frames == 0) return;
    std::vector<float> rows((size_t)(n_ids + n_frames) * kD);
    for (int i = 0; i < n_ids; i++) {
        if (ids[i] < 0 || ids[i] >= 4001) throw std::runtime_error("token id out of range");
        memcpy(&rows[(size_t)i * kD], &w_.text_emb[(size_t)ids[i] * kD], kD * 4);
    }
    for (int f = 0; f < n_frames; f++) frame_input(f == 0 ? nullptr : latents + (size_t)(f - 1) * kLatent, &rows[(size_t)(n_ids + f) * kD]);
    forward(st, rows.data(), n_ids + n_frames, h);
}

// ---------------------------------------------------------------- flow head

float FlowHead::sample(const float *c, const float *z, float *latent) const {
    const Weights &w = w_;
    float eos = dot(c, w.out_eos_w.data(), kD) + w.out_eos_b;
    alignas(16) float x[kD], y[kD], h[kD], m[kD];
    std::vector<float> mod(kHeadBlocks * 1536 + 1024);
    gemv_f16(z, 1, w.in_proj, w.in_proj_b.data(), x, nullptr, 1);
    gemv_f16(c, 1, w.cond_embed, w.cond_embed_b.data(), y, c_.pool, c_.n());
    for (int i = 0; i < kD; i++) y[i] += w.t_emb[i];
    silu_inplace(y, kD);
    gemv_f16(y, 1, w.ada_all, w.ada_all_b.data(), mod.data(), c_.pool, c_.n());
    for (int j = 0; j < kHeadBlocks; j++) {
        const float *shift = &mod[j * 1536], *scale = shift + kD, *gate = shift + 2 * kD;
        layernorm(x, kD, w.ln_w[j].data(), w.ln_b[j].data(), 1e-6f, h);
        for (int i = 0; i < kD; i++) h[i] = h[i] * (1.f + scale[i]) + shift[i];
        gemv_f16(h, 1, w.mlp0[j], w.mlp0_b[j].data(), m, c_.pool, c_.n());
        silu_inplace(m, kD);
        gemv_f16(m, 1, w.mlp2[j], w.mlp2_b[j].data(), h, c_.pool, c_.n());
        for (int i = 0; i < kD; i++) x[i] += gate[i] * h[i];
    }
    const float *fshift = &mod[kHeadBlocks * 1536], *fscale = fshift + kD;
    layernorm(x, kD, nullptr, nullptr, 1e-6f, h);
    for (int i = 0; i < kD; i++) h[i] = h[i] * (1.f + fscale[i]) + fshift[i];
    float v[kLatent];
    gemv_f16(h, 1, w.final_lin, w.final_b.data(), v, nullptr, 1);
    for (int i = 0; i < kLatent; i++) latent[i] = z[i] + v[i];
    return eos;
}

// ---------------------------------------------------------------- Mimi decoder

static constexpr int kRing = 512;  // > context 250 + 16 new rows

Mimi::Mimi(const Weights &w, Ctx c) : w_(w), c_(c) {}

// The attention ring holds only rows written before they are read (positions first..pos of this
// chunk), and a conv buffer's rows after its history are staged before each conv, so a reset
// zeroes the history rows, the tails and the upsampler's tail only.
void Mimi::reset() {
    pos_ = 0;
    auto init = [&](ConvBuf &b, int H, int C, int T) {
        if (!alloc_) { b.H = H; b.C = C; b.buf.resize((size_t)(H + T) * C); }
        std::fill(b.buf.begin(), b.buf.begin() + (size_t)H * C, 0.f);
    };
    if (!alloc_) for (int l = 0; l < kMimiLayers; l++) { Kc_[l].resize((size_t)kRing * kD); Vc_[l].resize((size_t)kRing * kD); }
    up_tail_.assign(16 * 512, 0.f);
    init(b0_, 6, 512, 16);
    init(b1_, 2, 256, 96);
    init(b2_, 2, 128, 480);
    init(b3_, 2, 64, 1920);
    init(bo_, 2, 64, 1920);
    t1_.assign(6 * 256, 0.f);
    t2_.assign(5 * 128, 0.f);
    t3_.assign(4 * 64, 0.f);
    alloc_ = true;
}

// Conv over the staged rows of cb (history H + T new rows); y [T][cout]; then keep the last H rows.
void Mimi::conv(const ConvW &cw, ConvBuf &cb, int T, float *y) {
    sgemm(cb.buf.data(), T, cw.p, cw.b.data(), y, c_.pool, c_.n(), cb.C);
    if (cb.H) memmove(cb.buf.data(), cb.buf.data() + (size_t)T * cb.C, (size_t)cb.H * cb.C * 4);
}

template <class F> void Mimi::par(int n, int align, F fn) {
    const int nth = c_.n();
    if (!c_.pool || nth <= 1) { fn(0, n); return; }
    c_.pool->run(nth, [&](int tid, int k) { int a, b; ThreadPool::split(n, tid, k, align, a, b); if (a < b) fn(a, b); });
}

// The output has (T-1)*s + k rows; rows >= T*s are the new tail. A row r is its bias, plus the
// GEMM's rows of t = r/s - 1 and r/s (ascending, those that exist), plus the old tail if r < k-s:
// each output row on its own, by the threads.
void Mimi::convtr(const ConvTrW &cw, std::vector<float> &tail, const float *x, int T, float *y) {
    const int k = cw.k, s = cw.s, co = cw.cout, ov = k - s, L = (T - 1) * s + k;
    Z_.resize((size_t)T * k * co);
    sgemm(x, T, cw.p, nullptr, Z_.data(), c_.pool, c_.n());
    tail_.resize((size_t)ov * co);
    par(L, 1, [&](int r0, int r1) {
        float row[512];
        for (int r = r0; r < r1; r++) {
            float *dst = r < T * s ? y + (size_t)r * co : row;
            memcpy(dst, cw.b.data(), co * 4);
            const int t_lo = r - k + 1 <= 0 ? 0 : (r - k + s) / s, t_hi = std::min(T - 1, r / s);
            for (int t = t_lo; t <= t_hi; t++) {
                const float *src = &Z_[(size_t)t * k * co + (size_t)(r - t * s) * co];
                for (int o = 0; o < co; o += 4) vst1q_f32(dst + o, vaddq_f32(vld1q_f32(dst + o), vld1q_f32(src + o)));
            }
            if (r < ov) for (int o = 0; o < co; o++) dst[o] += tail[(size_t)r * co + o];
            if (r >= T * s) for (int o = 0; o < co; o++) tail_[(size_t)(r - T * s) * co + o] = dst[o] - cw.b[o];
        }
    });
    tail.swap(tail_);
}

void Mimi::decode(const float *latent, float *pcm) {
    const Weights &w = w_;
    const int T = 16;
    float l[kLatent], p[kD];
    for (int i = 0; i < kLatent; i++) l[i] = latent[i] * w.emb_std[i] + w.emb_mean[i];
    for (int o = 0; o < kD; o++) p[o] = dot(l, &w.q_proj[o * kLatent], kLatent);
    x_.resize((size_t)T * kD);
    for (int c = 0; c < kD; c++) {
        const float *uw = &w.upsample[c * 32];
        for (int j = 0; j < 16; j++) {
            x_[(size_t)j * kD + c] = p[c] * uw[j] + up_tail_[(size_t)j * kD + c];
            up_tail_[(size_t)j * kD + c] = p[c] * uw[16 + j];
        }
    }
    h_.resize((size_t)T * kD); qkv_.resize((size_t)T * 3 * kD); a_.resize((size_t)T * kD); f_.resize((size_t)T * kFF);
    float cs[T * 64];
    rope_angles(pos_, T, cs);
    for (int L_ = 0; L_ < kMimiLayers; L_++) {
        const MimiLayerW &M = w.M[L_];
        for (int t = 0; t < T; t++) layernorm(&x_[t * kD], kD, M.n1w.data(), M.n1b.data(), 1e-5f, &h_[t * kD]);
        M.in_proj.apply(h_.data(), T, qkv_.data(), c_);
        for (int t = 0; t < T; t++) {
            float *q = &qkv_[(size_t)t * 3 * kD], *k = q + kD, *v = q + 2 * kD;
            long pos = pos_ + t;
            rope(q, cs + t * 64); rope(k, cs + t * 64);
            memcpy(&Kc_[L_][(pos % kRing) * kD], k, kD * 4);
            memcpy(&Vc_[L_][(pos % kRing) * kD], v, kD * 4);
        }
        const float *Kp = Kc_[L_].data(), *Vp = Vc_[L_].data();
        auto job = [&](int tid, int nth) {   // head by head, as in FlowLM::forward
            float sc[kMimiContext];
            int t0, t1;
            ThreadPool::split(T * kHeads, tid, nth, 1, t0, t1);
            for (int task = t0; task < t1; task++) {
                int hh = task / T, t = task % T;
                long pos = pos_ + t, first = std::max(0L, pos - (kMimiContext - 1));
                attend_head(&qkv_[(size_t)t * 3 * kD + hh * kHeadDim], (int)(pos - first + 1),
                            [&](int j) { return Kp + ((first + j) % kRing) * kD + hh * kHeadDim; },
                            [&](int j) { return Vp + ((first + j) % kRing) * kD + hh * kHeadDim; },
                            &a_[(size_t)t * kD + hh * kHeadDim], sc);
            }
        };
        if (c_.pool) c_.pool->run(c_.n(), job); else job(0, 1);
        M.out_proj.apply(a_.data(), T, h_.data(), c_);
        for (int t = 0; t < T; t++) for (int i = 0; i < kD; i++) x_[t * kD + i] += M.ls1[i] * h_[t * kD + i];
        for (int t = 0; t < T; t++) layernorm(&x_[t * kD], kD, M.n2w.data(), M.n2b.data(), 1e-5f, &h_[t * kD]);
        M.lin1.apply(h_.data(), T, f_.data(), c_);
        par((int)f_.size(), 4, [&](int a, int b) { gelu_erf_inplace(&f_[a], b - a); });
        M.lin2.apply(f_.data(), T, h_.data(), c_);
        for (int t = 0; t < T; t++) for (int i = 0; i < kD; i++) x_[t * kD + i] += M.ls2[i] * h_[t * kD + i];
    }
    pos_ += T;
    // SEANet decoder, time-major [T][C]
    // the elementwise work by the threads, in parts of whole vectors of 4 (each element as alone)
    auto stage = [&](ConvBuf &b, const float *src, int Tn, bool elu) {
        float *d = b.buf.data() + (size_t)b.H * b.C;
        par(Tn * b.C, 4, [&](int i0, int i1) {
            memcpy(d + i0, src + i0, (size_t)(i1 - i0) * 4);
            if (elu) elu_inplace(d + i0, i1 - i0);
        });
    };
    auto elu = [&](std::vector<float> &v) { par((int)v.size(), 4, [&](int a, int b) { elu_inplace(&v[a], b - a); }); };
    auto resblock = [&](std::vector<float> &z, int Tn, const ConvW &ca, const ConvW &cb, ConvBuf &buf) {
        stage(buf, z.data(), Tn, true);
        m_.resize((size_t)Tn * ca.cout);
        conv(ca, buf, Tn, m_.data());
        elu(m_);
        r_.resize((size_t)Tn * cb.cout);
        sgemm(m_.data(), Tn, cb.p, cb.b.data(), r_.data(), c_.pool, c_.n());
        par((int)z.size(), 4, [&](int a, int b) {
            for (int i = a; i < b; i += 4) vst1q_f32(&z[i], vaddq_f32(vld1q_f32(&z[i]), vld1q_f32(&r_[i])));
        });
    };
    stage(b0_, x_.data(), 16, false);
    z0_.resize((size_t)16 * 512);
    conv(w.c0, b0_, 16, z0_.data());
    elu(z0_);
    z1_.resize((size_t)96 * 256);
    convtr(w.up1, t1_, z0_.data(), 16, z1_.data());
    resblock(z1_, 96, w.r1a, w.r1b, b1_);
    elu(z1_);
    z2_.resize((size_t)480 * 128);
    convtr(w.up2, t2_, z1_.data(), 96, z2_.data());
    resblock(z2_, 480, w.r2a, w.r2b, b2_);
    elu(z2_);
    z3_.resize((size_t)1920 * 64);
    convtr(w.up3, t3_, z2_.data(), 480, z3_.data());
    resblock(z3_, 1920, w.r3a, w.r3b, b3_);
    stage(bo_, z3_.data(), 1920, true);
    const float *ow = w.cout.w_raw.data();
    par(1920, 1, [&](int a, int b) { for (int t = a; t < b; t++) pcm[t] = dot(bo_.buf.data() + (size_t)t * 64, ow, 3 * 64) + w.cout.b[0]; });
    memmove(bo_.buf.data(), bo_.buf.data() + (size_t)1920 * 64, (size_t)2 * 64 * 4);
}

}  // namespace p40
