#include "model.h"

#include <arm_neon.h>

#include <cerrno>
#include <cmath>
#include <chrono>
#include <complex>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "ckpt.h"
#include "newfile.h"
#include "threadpool.h"

namespace stt {

bool g_prof_on = false;
double g_prof[P_N] = {0};
static double prof_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct ProfScope {
    ProfStage s; double t0;
    explicit ProfScope(ProfStage st) : s(st), t0(g_prof_on ? prof_now() : 0) {}
    ~ProfScope() { if (g_prof_on) g_prof[s] += prof_now() - t0; }
};
void prof_report() {
    static const char *names[P_N] = {"subsample", "layernorm+residual", "ff linears+silu", "q/k/v", "attention core", "att out", "conv pw1+glu/pw2", "conv depthwise", "mel+norm", "decoder lstm", "decoder joint"};
    double tot = 0; for (double v : g_prof) tot += v;
    for (int i = 0; i < P_N; i++) fprintf(stderr, "  %-20s %8.1f ms %5.1f%%\n", names[i], g_prof[i], 100 * g_prof[i] / (tot + 1e-9));
    fprintf(stderr, "  %-20s %8.1f ms\n", "total", tot);
}

// ---------------------------------------------------------------- helpers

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

static void layernorm(const float *x, int n, const float *w, const float *b, float *y) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 8) { s0 = vaddq_f32(s0, vld1q_f32(x + i)); s1 = vaddq_f32(s1, vld1q_f32(x + i + 4)); }
    const float mean = vaddvq_f32(vaddq_f32(s0, s1)) / n;
    const float32x4_t m = vdupq_n_f32(mean);
    float32x4_t v0 = vdupq_n_f32(0), v1 = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x + i), m), d1 = vsubq_f32(vld1q_f32(x + i + 4), m);
        v0 = vfmaq_f32(v0, d0, d0); v1 = vfmaq_f32(v1, d1, d1);
    }
    const float32x4_t inv = vdupq_n_f32(1.f / std::sqrt(vaddvq_f32(vaddq_f32(v0, v1)) / n + 1e-5f));
    for (int i = 0; i < n; i += 4)
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(b + i), vmulq_f32(vsubq_f32(vld1q_f32(x + i), m), inv), vld1q_f32(w + i)));
}

static inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }

void Lin::set(const std::vector<float> &W, int n, int k, const std::vector<float> *bias, Prec p, int i8_block) {
    N = n; K = k; prec = p;
    if (W.size() != (size_t)n * k) throw std::runtime_error("Lin: size mismatch");
    if (p == Prec::Q8W) {   // Q8_0 rounding of the weights (as Q8Mat), kept in f32
        std::vector<float> Wq(W.size());
        for (int o = 0; o < n; o++)
            for (int b0 = 0; b0 < k; b0 += 32) {
                const float *s = &W[(size_t)o * k + b0];
                float amax = 0; for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(s[i]));
                float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f, df = (float)(_Float16)dd;
                for (int i = 0; i < 32; i++) Wq[(size_t)o * k + b0 + i] = (float)std::lround(s[i] * id) * df;
            }
        prec = Prec::F32;
        f.pack(Wq.data(), n, k);
    } else if (p == Prec::F32) f.pack(W.data(), n, k);
    else if (p == Prec::I8) {
        const int kb = i8_block > 0 && k % i8_block == 0 ? i8_block : k;
        const int np = (n + 7) / 8 * 8;   // zero rows up to a multiple of 8; apply() drops them
        if (np == n) i8.quantize(W.data(), n, k, kb);
        else { std::vector<float> Wp((size_t)np * k, 0.f); memcpy(Wp.data(), W.data(), W.size() * 4); i8.quantize(Wp.data(), np, k, kb); }
    }
    else if (p == Prec::F16) h.pack(W.data(), n, k);
    else q.quantize(W.data(), n, k);
    if (bias) b = *bias; else b.clear();
}
void Lin::apply_q(const I8Act &a, float *y, const Ctx &c, bool silu) const {
    if (!fused_i8()) throw std::runtime_error("Lin::apply_q: not an I8 linear without padding columns");
    gemm_i8(a, i8, b.empty() ? nullptr : b.data(), y, c.pool, c.nth, silu);
}

void Lin::apply(const float *x, int M, float *y, const Ctx &c) const {
    const float *bb = b.empty() ? nullptr : b.data();
    if (prec == Prec::F32) sgemm(x, M, f, bb, y, c.pool, c.nth);
    else if (prec == Prec::F16) sgemm_f16(x, M, h, bb, y, c.pool, c.nth);
    else if (prec == Prec::I8) {
        thread_local I8Act a;
        a.quantize(x, M, K, i8.KB, c.pool, c.nth);
        if (i8.N == N) gemm_i8(a, i8, bb, y, c.pool, c.nth);
        else {
            thread_local std::vector<float> tmp, bp;
            tmp.resize((size_t)M * i8.N);
            if (bb) { bp.assign(i8.N, 0.f); memcpy(bp.data(), bb, N * 4); }
            gemm_i8(a, i8, bb ? bp.data() : nullptr, tmp.data(), c.pool, c.nth);
            for (int m = 0; m < M; m++) memcpy(y + (size_t)m * N, &tmp[(size_t)m * i8.N], N * 4);
        }
    } else {
        thread_local Q8Act a;
        a.quantize(x, M, K);
        gemm_q8(a, q, y, c.pool, c.nth);
        if (bb) for (int m = 0; m < M; m++) for (int o = 0; o < N; o++) y[(size_t)m * N + o] += bb[o];
    }
}

// ---------------------------------------------------------------- weights

void Weights::load(const TorchCkpt &c, Prec EP, int IB) {
    fb = c.f32("preprocessor.featurizer.fb", 128 * 257);
    window = c.f32("preprocessor.featurizer.window", 400);
    const std::string P = "encoder.pre_encode.";
    c0_w = c.f32(P + "conv.0.weight", 256 * 9); c0_b = c.f32(P + "conv.0.bias", 256);
    c2_w = c.f32(P + "conv.2.weight", 256 * 9); c2_b = c.f32(P + "conv.2.bias", 256);
    c5_w = c.f32(P + "conv.5.weight", 256 * 9); c5_b = c.f32(P + "conv.5.bias", 256);
    const Prec SP = EP == Prec::I8 ? Prec::I8 : Prec::F32;   // subsampling linears
    { auto b3 = c.f32(P + "conv.3.bias", 256); c3.set(c.f32(P + "conv.3.weight", 256 * 256), 256, 256, &b3, SP, IB); }
    { auto b6 = c.f32(P + "conv.6.bias", 256); c6.set(c.f32(P + "conv.6.weight", 256 * 256), 256, 256, &b6, SP, IB); }
    { auto bo = c.f32(P + "out.bias", 1024); sub_out.set(c.f32(P + "out.weight", 1024 * 4096), 1024, 4096, &bo, SP, IB); }
    for (int l = 0; l < kLayers; l++) {
        const std::string p = "encoder.layers." + std::to_string(l) + ".";
        LayerW &L_ = L[l];
        L_.ln_ff1_w = c.f32(p + "norm_feed_forward1.weight", kD); L_.ln_ff1_b = c.f32(p + "norm_feed_forward1.bias", kD);
        L_.ln_att_w = c.f32(p + "norm_self_att.weight", kD); L_.ln_att_b = c.f32(p + "norm_self_att.bias", kD);
        L_.ln_conv_w = c.f32(p + "norm_conv.weight", kD); L_.ln_conv_b = c.f32(p + "norm_conv.bias", kD);
        L_.ln_ff2_w = c.f32(p + "norm_feed_forward2.weight", kD); L_.ln_ff2_b = c.f32(p + "norm_feed_forward2.bias", kD);
        L_.ln_out_w = c.f32(p + "norm_out.weight", kD); L_.ln_out_b = c.f32(p + "norm_out.bias", kD);
        auto half = [](std::vector<float> v) { for (auto &x : v) x *= 0.5f; return v; };
        L_.ff1_1.set(c.f32(p + "feed_forward1.linear1.weight", (size_t)kFF * kD), kFF, kD, nullptr, EP, IB);
        L_.ff1_2.set(half(c.f32(p + "feed_forward1.linear2.weight", (size_t)kD * kFF)), kD, kFF, nullptr, EP, IB);
        L_.ff2_1.set(c.f32(p + "feed_forward2.linear1.weight", (size_t)kFF * kD), kFF, kD, nullptr, EP, IB);
        L_.ff2_2.set(half(c.f32(p + "feed_forward2.linear2.weight", (size_t)kD * kFF)), kD, kFF, nullptr, EP, IB);
        {   // q, k, v as one [3072][1024] matrix: one pass over the input
            std::vector<float> qkv = c.f32(p + "self_attn.linear_q.weight", kD * kD);
            for (const char *nm : {"self_attn.linear_k.weight", "self_attn.linear_v.weight"}) {
                std::vector<float> m = c.f32(p + nm, kD * kD);
                qkv.insert(qkv.end(), m.begin(), m.end());
            }
            L_.qkv.set(qkv, 3 * kD, kD, nullptr, EP, IB);
        }
        L_.out.set(c.f32(p + "self_attn.linear_out.weight", kD * kD), kD, kD, nullptr, EP, IB);
        L_.pos.set(c.f32(p + "self_attn.linear_pos.weight", kD * kD), kD, kD, nullptr, Prec::F32);   // table only, built in f32
        L_.pos_u = c.f32(p + "self_attn.pos_bias_u", kD);
        L_.pos_v = c.f32(p + "self_attn.pos_bias_v", kD);
        L_.pw1.set(c.f32(p + "conv.pointwise_conv1.weight", 2 * kD * kD), 2 * kD, kD, nullptr, EP, IB);
        L_.pw2.set(c.f32(p + "conv.pointwise_conv2.weight", kD * kD), kD, kD, nullptr, EP, IB);
        auto dw = c.f32(p + "conv.depthwise_conv.weight", kD * kConvK);
        auto g = c.f32(p + "conv.batch_norm.weight", kD), be = c.f32(p + "conv.batch_norm.bias", kD);
        auto rm = c.f32(p + "conv.batch_norm.running_mean", kD), rv = c.f32(p + "conv.batch_norm.running_var", kD);
        L_.dw_w.resize(kD * kConvK); L_.dw_b.resize(kD);
        for (int ch = 0; ch < kD; ch++) {
            float s = g[ch] / std::sqrt(rv[ch] + 1e-5f);
            for (int j = 0; j < kConvK; j++) L_.dw_w[ch * kConvK + j] = dw[ch * kConvK + j] * s;
            L_.dw_b[ch] = be[ch] - rm[ch] * s;
        }
        L_.dw_wt.resize(kConvK * kD);
        for (int ch = 0; ch < kD; ch++) for (int j = 0; j < kConvK; j++) L_.dw_wt[(size_t)j * kD + ch] = L_.dw_w[ch * kConvK + j];
    }
    const std::string D = "decoder.prediction.";
    const Prec DP = EP == Prec::F32 ? Prec::F32 : EP == Prec::I8 ? Prec::I8 : Prec::F16;   // decoder precision
    embed = c.f32(D + "embed.weight", 8193 * 640);
    for (int l = 0; l < 2; l++) {
        std::string s = std::to_string(l);
        auto wi = c.f32(D + "dec_rnn.lstm.weight_ih_l" + s, 2560 * 640), wh = c.f32(D + "dec_rnn.lstm.weight_hh_l" + s, 2560 * 640);
        auto bi = c.f32(D + "dec_rnn.lstm.bias_ih_l" + s, 2560), bh = c.f32(D + "dec_rnn.lstm.bias_hh_l" + s, 2560);
        std::vector<float> W((size_t)2560 * 1280), bs(2560);
        for (int r = 0; r < 2560; r++) {
            memcpy(&W[(size_t)r * 1280], &wi[(size_t)r * 640], 640 * 4);
            memcpy(&W[(size_t)r * 1280 + 640], &wh[(size_t)r * 640], 640 * 4);
            bs[r] = bi[r] + bh[r];
        }
        lstm[l].set(W, 2560, 1280, &bs, DP, IB);
    }
    { auto bb = c.f32("joint.enc.bias", 640); j_enc.set(c.f32("joint.enc.weight", 640 * 1024), 640, 1024, &bb, DP, IB); }
    { auto bb = c.f32("joint.pred.bias", 640); j_pred.set(c.f32("joint.pred.weight", 640 * 640), 640, 640, &bb, DP, IB); }
    { auto bb = c.f32("joint.joint_net.2.bias", kJoint); j_out.set(c.f32("joint.joint_net.2.weight", (size_t)kJoint * 640), kJoint, 640, &bb, DP, IB); }
}

// ---------------------------------------------------------------- weight file

namespace {
constexpr uint32_t kMagic = 0x57574b50;  // "PKWW"
constexpr uint32_t kVersion = 5;   // 5: fused LSTM matrices, f16 decoder; 4: fused q/k/v; 3: I8, position tables
struct Writer {
    FILE *f;
    uint32_t ver = kVersion;
    void raw(const void *p, size_t n) {
        if (n && fwrite(p, 1, n, f) != n) throw std::runtime_error(std::string("weight file: write failed: ") + strerror(errno));
    }
    void i(int &v) { raw(&v, 4); }
    template <class T> void vec(std::vector<T> &v) { uint64_t n = v.size(); raw(&n, 8); raw(v.data(), n * sizeof(T)); }
};
struct Reader {
    FILE *f;
    uint32_t ver = kVersion;
    uint64_t left = 0;                 // the file's bytes that are still to come
    uint64_t shape = 1469598103934665603ull;   // a hash (FNV-1a) of every size in the file, in order
    void size(uint64_t v) { for (int k = 0; k < 8; k++) { shape ^= (v >> (8 * k)) & 255; shape *= 1099511628211ull; } }
    void raw(void *p, size_t n) {
        if (n > left) throw std::runtime_error("weight file: truncated");
        errno = 0;
        if (n && fread(p, 1, n, f) != n) throw std::runtime_error(ferror(f) ? std::string("cannot read it: ") + strerror(errno) : "weight file: truncated");
        left -= n;
    }
    void i(int &v) { raw(&v, 4); size((uint64_t)(int64_t)v); }
    template <class T> void vec(std::vector<T> &v) {
        uint64_t n; raw(&n, 8);
        if (n > left / sizeof(T)) throw std::runtime_error("weight file: a length beyond its end");
        size(n);
        v.resize(n); raw(v.data(), n * sizeof(T));
    }
};
template <class Ar> void ser(Ar &ar, Lin &l) {
    ar.i(l.N); ar.i(l.K);
    int p = (int)l.prec; ar.i(p); l.prec = (Prec)p;
    ar.i(l.f.N); ar.i(l.f.K); ar.vec(l.f.p);
    ar.i(l.h.N); ar.i(l.h.K); ar.vec(l.h.p);
    ar.i(l.q.N); ar.i(l.q.K); ar.vec(l.q.g);
    ar.i(l.i8.N); ar.i(l.i8.K); ar.i(l.i8.KB); ar.vec(l.i8.w); ar.vec(l.i8.s);
    ar.vec(l.b);
}
}  // namespace

template <class Ar> void Weights::serialize(Ar &ar) {
    ar.vec(fb); ar.vec(window);
    ar.vec(c0_w); ar.vec(c0_b); ar.vec(c2_w); ar.vec(c2_b); ar.vec(c5_w); ar.vec(c5_b);
    ser(ar, c3); ser(ar, c6); ser(ar, sub_out);
    for (auto &L_ : L) {
        ar.vec(L_.ln_ff1_w); ar.vec(L_.ln_ff1_b); ar.vec(L_.ln_att_w); ar.vec(L_.ln_att_b); ar.vec(L_.ln_conv_w); ar.vec(L_.ln_conv_b);
        ar.vec(L_.ln_ff2_w); ar.vec(L_.ln_ff2_b); ar.vec(L_.ln_out_w); ar.vec(L_.ln_out_b);
        ser(ar, L_.ff1_1); ser(ar, L_.ff1_2); ser(ar, L_.ff2_1); ser(ar, L_.ff2_2);
        ser(ar, L_.qkv); ser(ar, L_.out);
        ar.vec(L_.pos_u); ar.vec(L_.pos_v);
        ser(ar, L_.pw1); ser(ar, L_.pw2);
        ar.vec(L_.dw_w); ar.vec(L_.dw_b);
    }
    for (auto &t : pos_tab) ar.vec(t);
    ar.vec(embed);
    ser(ar, lstm[0]); ser(ar, lstm[1]);
    ser(ar, j_enc); ser(ar, j_pred); ser(ar, j_out);
}

void Weights::save(const std::string &path) const {
    // The caller goes on without the file when this throws (a full disk, say), and the next start
    // tries again. Nothing of it is left then: it is as large as the weights.
    NewFile file(path);
    Writer w{file.f};
    uint32_t hdr[2] = {kMagic, kVersion};
    w.raw(hdr, 8);
    const_cast<Weights *>(this)->serialize(w);
    file.commit();
}

void Weights::load_file(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    Reader r{f};
    struct stat st;
    if (fstat(fileno(f), &st) == 0) r.left = (uint64_t)st.st_size;
    try {
        uint32_t hdr[2];
        r.raw(hdr, 8);
        if (hdr[0] != kMagic || hdr[1] != kVersion) throw std::runtime_error("not a pk weight file of version " + std::to_string(kVersion));
        r.ver = hdr[1];
        serialize(r);
        char extra;
        if (fread(&extra, 1, 1, f) == 1) throw std::runtime_error("trailing data");
    } catch (const std::exception &e) { fclose(f); throw std::runtime_error(path + ": " + e.what() + " (delete it to make it again from the checkpoint)"); }
    fclose(f);
    shape = r.shape;
}

void Weights::derive() {
    for (auto &L_ : L) {
        if (L_.dw_w.size() != (size_t)kConvK * kD) throw std::runtime_error("weight file: a convolution has another size than the model's");
        L_.dw_wt.resize(kConvK * kD);
        for (int ch = 0; ch < kD; ch++) for (int j = 0; j < kConvK; j++) L_.dw_wt[(size_t)j * kD + ch] = L_.dw_w[ch * kConvK + j];
    }
}

// ---------------------------------------------------------------- front end

static void fft512(std::complex<double> *a) {
    const int n = 512;
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = -2 * M_PI / len;
        std::complex<double> wl(std::cos(ang), std::sin(ang));
        for (int i = 0; i < n; i += len) {
            std::complex<double> w(1);
            for (int j = 0; j < len / 2; j++) {
                std::complex<double> u = a[i + j], v = a[i + j + len / 2] * w;
                a[i + j] = u + v; a[i + j + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

void mel_frames(const Weights &w, const float *x, int n, std::vector<float> &out) {
    const int M = n / kHop + 1;
    std::vector<float> z((size_t)n + 512, 0.f);
    for (int i = 0; i < n; i++) z[256 + i] = i == 0 ? x[0] : x[i] - 0.97f * x[i - 1];
    // symmetric Hann(400) as in np.hanning (float64), centered in the 512 frame
    double win[400];
    for (int i = 0; i < 400; i++) win[i] = 0.5 - 0.5 * std::cos(2 * M_PI * i / 399.0);
    out.assign((size_t)M * kMel, 0.f);
    std::complex<double> buf[512];
    float P[257];
    for (int m = 0; m < M; m++) {
        const float *fr = &z[(size_t)m * kHop];
        for (int k = 0; k < 512; k++) buf[k] = (k >= 56 && k < 456) ? fr[k] * win[k - 56] : 0.0;
        fft512(buf);
        for (int f = 0; f <= 256; f++) { float a = (float)std::abs(buf[f]); P[f] = a * a; }
        for (int b = 0; b < kMel; b++) {
            float e = 0;
            for (int f = 0; f <= 256; f++) e += P[f] * w.fb[(size_t)b * 257 + f];
            out[(size_t)m * kMel + b] = std::log(e + 5.9604644775390625e-8f);
        }
    }
}

void normalize_features(std::vector<float> &f, int M, int L) {
    if (L < 2) throw std::runtime_error("audio too short: needs at least 2 hops (320 samples)");
    for (int b = 0; b < kMel; b++) {
        double s = 0;
        for (int m = 0; m < L; m++) s += f[(size_t)m * kMel + b];
        const double mean = s / L;
        double v = 0;
        for (int m = 0; m < L; m++) { double d = f[(size_t)m * kMel + b] - mean; v += d * d; }
        const float sd = (float)std::sqrt(v / (L - 1)) + 1e-5f;
        for (int m = 0; m < M; m++) {
            float &x = f[(size_t)m * kMel + b];
            x = m < L ? (float)((x - mean) / sd) : 0.f;
        }
    }
}

// ---------------------------------------------------------------- encoder

static inline int down(int n) { return (n - 1) / 2 + 1; }  // k3 s2 p1

// A work buffer of at least n floats: grown when needed, never shrunk or zeroed here.
static inline float *scratch(std::vector<float> &v, size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
}

void Weights::build_pos_tables(Ctx c) {
    const int R = 2 * kPosMax + 1;
    std::vector<float> pe((size_t)R * kD);
    for (int j = 0; j < R; j++) {
        float r = (float)(j - kPosMax);
        for (int i = 0; i < kD / 2; i++) {
            float wi = std::exp((float)(2 * i) * (-std::log(10000.f) / kD));
            float a = r * wi;
            pe[(size_t)j * kD + 2 * i] = std::sin(a);
            pe[(size_t)j * kD + 2 * i + 1] = std::cos(a);
        }
    }
    for (int l = 0; l < kLayers; l++) {
        pos_tab[l].resize((size_t)R * kD);
        L[l].pos.apply(pe.data(), R, pos_tab[l].data(), c);
        L[l].pos = Lin();   // only the table is needed from here on
    }
}

void Encoder::subsample(const float *feats, int M, int j0, int j1, float *out) const {
    const Weights &w = w_;
    const int T1 = down(M), T2 = down(T1);
    // needed row ranges of the second stage (clamped to valid rows; others are zero padding)
    const int a2 = std::max(0, 2 * j0 - 1), b2 = std::min(T2 - 1, 2 * (j1 - 1) + 1);
    const int F1 = 64, F2 = 32, F3 = 16;
    const int nth = c_.pool && c_.nth > 1 ? c_.nth : 1;
    // rows [0, n) split over the pool's threads: fn(r0, r1, tid)
    auto par = [&](int n, const std::function<void(int, int, int)> &fn) {
        if (nth <= 1 || n < 2) { fn(0, n, 0); return; }
        c_.pool->run(nth, [&](int tid, int nt) { int a, b; ThreadPool::split(n, tid, nt, 1, a, b); if (a < b) fn(a, b, tid); });
    };
    if (sub_wt_.empty()) {   // the 3x3 kernels as [9][256], once
        sub_wt_.resize(3 * 9 * kSubC);
        const std::vector<float> *W3[3] = {&w.c0_w, &w.c2_w, &w.c5_w};
        for (int m = 0; m < 3; m++)
            for (int c = 0; c < kSubC; c++) for (int k = 0; k < 9; k++) sub_wt_[(size_t)m * 9 * kSubC + k * kSubC + c] = (*W3[m])[c * 9 + k];
    }
    const float *w0t = sub_wt_.data(), *w2t = w0t + 9 * kSubC, *w5t = w2t + 9 * kSubC;
    // stage 1: conv0 + ReLU, one row t of [F1][256] (channel last)
    auto conv0_row = [&](int t, float *o) {
        for (int f = 0; f < F1; f++, o += kSubC) {
            float in[9];
            for (int dt = 0; dt < 3; dt++)
                for (int df = 0; df < 3; df++) {
                    int ti = 2 * t + dt - 1, fi = 2 * f + df - 1;
                    in[dt * 3 + df] = (ti >= 0 && ti < M && fi >= 0 && fi < kMel) ? feats[(size_t)ti * kMel + fi] : 0.f;
                }
            for (int c = 0; c < kSubC; c += 4) {
                float32x4_t sm = vld1q_f32(&w.c0_b[c]);
                for (int k = 0; k < 9; k++) sm = vfmaq_n_f32(sm, vld1q_f32(&w0t[k * kSubC + c]), in[k]);
                vst1q_f32(o + c, vmaxq_f32(sm, vdupq_n_f32(0)));
            }
        }
    };
    // depthwise 3x3 s2 p1: output row t (Fo columns) from the rows row(ti) of a stage with Ti
    // valid rows and Fi columns, the taps in the order dt, df
    auto dw_row = [](const std::function<const float *(int)> &row, int t, int Ti, int Fi, const float *wt, const float *B, int Fo, float *y) {
        const float *xr[3];
        for (int dt = 0; dt < 3; dt++) { const int ti = 2 * t + dt - 1; xr[dt] = ti >= 0 && ti < Ti ? row(ti) : nullptr; }
        for (int f = 0; f < Fo; f++) {
            float *o = y + (size_t)f * kSubC;
            memcpy(o, B, kSubC * 4);
            for (int dt = 0; dt < 3; dt++) {
                if (!xr[dt]) continue;
                for (int df = 0; df < 3; df++) {
                    const int fi = 2 * f + df - 1;
                    if (fi < 0 || fi >= Fi) continue;
                    const float *xi = xr[dt] + (size_t)fi * kSubC;
                    const float *wk = wt + (dt * 3 + df) * kSubC;
                    for (int c = 0; c < kSubC; c += 4) vst1q_f32(o + c, vfmaq_f32(vld1q_f32(o + c), vld1q_f32(wk + c), vld1q_f32(xi + c)));
                }
            }
        }
    };
    // stage 2: each thread computes the conv0 rows its depthwise rows need into a ring of three
    // rows (row ti in slot ti % 3), so the first stage's output stays in the core's cache
    const int n2 = b2 - a2 + 1;
    const size_t R1 = (size_t)F1 * kSubC;
    float *ring = scratch(s1_, (size_t)nth * 3 * R1);
    float *d2 = scratch(d2_, (size_t)n2 * F2 * kSubC);
    par(n2, [&](int r0, int r1, int tid) {
        float *rg = ring + (size_t)tid * 3 * R1;
        int held[3] = {-1, -1, -1};
        auto row = [&](int ti) -> const float * {
            float *r = rg + (size_t)(ti % 3) * R1;
            if (held[ti % 3] != ti) { conv0_row(ti, r); held[ti % 3] = ti; }
            return r;
        };
        for (int t = a2 + r0; t < a2 + r1; t++) dw_row(row, t, T1, F1, w2t, w.c2_b.data(), F2, d2 + (size_t)(t - a2) * F2 * kSubC);
    });
    auto relu = [](float x) { return std::max(x, 0.f); };
    float *s2 = scratch(s2_, (size_t)n2 * F2 * kSubC);
    w.c3.apply(d2, n2 * F2, s2, c_);
    const size_t R2 = (size_t)F2 * kSubC;
    par(n2, [&](int r0, int r1, int) { for (size_t i = r0 * R2; i < r1 * R2; i++) s2[i] = relu(s2[i]); });
    const int n3 = j1 - j0;
    float *d3 = scratch(d3_, (size_t)n3 * F3 * kSubC);
    for (int t = j0; t < j1; t++)
        for (int dt = 0; dt < 3; dt++) {
            const int ti = 2 * t + dt - 1;
            if (ti >= 0 && ti < T2 && (ti < a2 || ti > b2)) throw std::runtime_error("subsample: row outside computed range");
        }
    par(n3, [&](int r0, int r1, int) {
        auto row = [&](int ti) -> const float * { return s2 + (size_t)(ti - a2) * R2; };
        for (int t = j0 + r0; t < j0 + r1; t++) dw_row(row, t, T2, F2, w5t, w.c5_b.data(), F3, d3 + (size_t)(t - j0) * F3 * kSubC);
    });
    float *s3 = scratch(s3_, (size_t)n3 * F3 * kSubC);
    w.c6.apply(d3, n3 * F3, s3, c_);
    float *flat = scratch(flat_, (size_t)n3 * 4096);
    par(n3, [&](int r0, int r1, int) {
        for (int t = r0; t < r1; t++)
            for (int f = 0; f < F3; f++)
                for (int c = 0; c < kSubC; c++) flat[(size_t)t * 4096 + c * 16 + f] = relu(s3[((size_t)t * F3 + f) * kSubC + c]);
    });
    w.sub_out.apply(flat, n3, out, c_);
}

void Encoder::layer(int li, float *x, int n) const {
    const LayerW &L = w_.L[li];
    const size_t TD = (size_t)n * kD;
    float *h = scratch(h_, TD), *f = scratch(f_, (size_t)n * kFF), *y = scratch(y_, TD);
    // rows [0, n) split over the pool's threads
    auto par = [&](const std::function<void(int, int)> &fn) {
        if (!c_.pool || c_.nth <= 1 || n < 2) { fn(0, n); return; }
        c_.pool->run(c_.nth, [&](int tid, int nt) { int a, b; ThreadPool::split(n, tid, nt, 1, a, b); if (a < b) fn(a, b); });
    };
    // The input of linear l (K columns), row t made by row(t, dst): for an I8 linear each row is
    // quantized as soon as it is made (one pass over the rows, the same values as quantizing the
    // finished rows), else the rows are kept in buf for Lin::apply. mul() then runs the linear.
    auto input = [&](const Lin &l, int K, float *buf, const std::function<void(int, float *)> &row) {
        if (l.fused_i8()) {
            qa_.prepare(n, K, l.i8.KB);
            par([&](int t0, int t1) {
                thread_local std::vector<float> tmp;
                float *r = scratch(tmp, kFF);
                for (int t = t0; t < t1; t++) { row(t, r); qa_.quantize_row(r, t); }
            });
        } else par([&](int t0, int t1) { for (int t = t0; t < t1; t++) row(t, buf + (size_t)t * K); });
    };
    auto mul = [&](const Lin &l, const float *buf, float *out) {
        if (l.fused_i8()) l.apply_q(qa_, out, c_); else l.apply(buf, n, out, c_);
    };
    // x += y (the residual of the module before, if any), then a layer norm of x
    auto resid_ln = [&](bool resid, const std::vector<float> &lnw, const std::vector<float> &lnb) {
        return [&x, &y, resid, lw = lnw.data(), lb = lnb.data()](int t, float *dst) {
            float *xt = x + (size_t)t * kD;
            if (resid) {
                const float *yt = y + (size_t)t * kD;
                for (int i = 0; i < kD; i += 4) vst1q_f32(xt + i, vaddq_f32(vld1q_f32(xt + i), vld1q_f32(yt + i)));
            }
            layernorm(xt, kD, lw, lb, dst);
        };
    };
    auto ff = [&](bool resid, const std::vector<float> &lw, const std::vector<float> &lb, const Lin &l1, const Lin &l2) {
        { ProfScope ps(P_LN); input(l1, kD, h, resid_ln(resid, lw, lb)); }
        ProfScope ps(P_FF);
        if (l1.fused_i8() && l2.fused_i8()) {
            // the SiLU in the GEMM's output (the same values as silu_inplace over its rows), then
            // the rows quantized where they are
            l1.apply_q(qa_, f, c_, true);
            qa_.prepare(n, kFF, l2.i8.KB);
            par([&](int t0, int t1) { for (int t = t0; t < t1; t++) qa_.quantize_row(f + (size_t)t * kFF, t); });
        } else {
            mul(l1, h, f);
            input(l2, kFF, f, [&](int t, float *dst) {
                const float *ft = f + (size_t)t * kFF;
                if (dst != ft) memcpy(dst, ft, kFF * 4);
                silu_inplace(dst, kFF);
            });
        }
        mul(l2, f, y);
    };
    ff(false, L.ln_ff1_w, L.ln_ff1_b, L.ff1_1, L.ff1_2);
    // relative-position self-attention
    {
        { ProfScope ps(P_LN); input(L.qkv, kD, h, resid_ln(true, L.ln_att_w, L.ln_att_b)); }
        float *qkv = scratch(qkv_, (size_t)n * 3 * kD), *att = scratch(att_, TD);   // row t: q, k, v
        {
            ProfScope ps(P_QKV);
            mul(L.qkv, h, qkv);
        }
        const float *q = qkv, *k = qkv + kD, *v = qkv + 2 * kD;
        constexpr size_t QS = 3 * kD;
        ProfScope ps_att(P_ATT);
        // per head: AC = (q + u) K^T, BD = (q + v) P^T over relative positions r = i - k in
        // [-(n-1), n-1] (P rows from the table), scores (AC + BD[i][i-k]) / sqrt(d), softmax, S V.
        // The products are formed with the operands in place (K, V and P rows as they are, q
        // transposed once), as AC^T = K (q + u)^T and BD^T = P (q + v)^T; each sum is the same fma
        // chain over the same products as with packed operands, so the bits are those of sgemm.
        const float *P0 = &w_.pos_tab[li][(size_t)(kPosMax - (n - 1)) * kD];   // row ri: r = ri - (n-1)
        const float scale = 1.f / std::sqrt((float)kHeadDim);
        const int nr = 2 * n - 1, np4 = (n + 3) / 4 * 4, n16 = (n + 15) / 16 * 16;
        auto job = [&](int tid, int nth) {
            thread_local std::vector<float> qu, qv, act, bdt, sc;
            float *quT = scratch(qu, (size_t)kHeadDim * n16), *qvT = scratch(qv, (size_t)kHeadDim * n16);
            float *acT = scratch(act, (size_t)n * n16), *bdT = scratch(bdt, (size_t)nr * n16), *s = scratch(sc, (size_t)n * np4);
            for (int hh = tid; hh < kHeads; hh += nth) {
                const int off = hh * kHeadDim;
                // (q + u)^T and (q + v)^T: [128][n16], columns >= n zero
                for (int d = 0; d < kHeadDim; d++) {
                    const float u = L.pos_u[off + d], vb = L.pos_v[off + d];
                    float *qa = quT + (size_t)d * n16, *qb = qvT + (size_t)d * n16;
                    for (int i = 0; i < n; i++) {
                        const float qi = q[(size_t)i * QS + off + d];
                        qa[i] = qi + u; qb[i] = qi + vb;
                    }
                    for (int i = n; i < n16; i++) qa[i] = qb[i] = 0.f;
                }
                sgemm_nopack(k + off, (int)QS, n, quT, n16, n16, kHeadDim, acT, n16);    // acT[kk][i]
                sgemm_nopack(P0 + off, kD, nr, qvT, n16, n16, kHeadDim, bdT, n16);       // bdT[i - kk + n - 1][i]
                for (int i = 0; i < n; i++) {
                    float *si = s + (size_t)i * np4;
                    float mx = -INFINITY;
                    for (int kk = 0; kk < n; kk++) {
                        si[kk] = (acT[(size_t)kk * n16 + i] + bdT[(size_t)(i - kk + n - 1) * n16 + i]) * scale;
                        mx = std::max(mx, si[kk]);
                    }
                    const float inv = 1.f / exp_sub_sum(si, n, mx);
                    for (int kk = 0; kk < n; kk++) si[kk] *= inv;
                }
                // S V with V rows in place: the chain over the n keys, then sgemm's zero padding to np4
                sgemm_nopack(s, np4, n, v + off, (int)QS, kHeadDim, n, att + off, kD, np4 > n);
            }
        };
        if (c_.pool) c_.pool->run(std::min(c_.nth, kHeads), job); else job(0, 1);
        if (g_prof_on) { g_prof[P_ATT] += prof_now() - ps_att.t0; ps_att.t0 = prof_now(); ps_att.s = P_OUT; }
        L.out.apply(att, n, y, c_);
    }
    // convolution module (depthwise k9, pad 4/4): left context from the cache, nothing beyond the rows
    {
        { ProfScope ps(P_LN); input(L.pw1, kD, h, resid_ln(true, L.ln_conv_w, L.ln_conv_b)); }
        float *a = scratch(a_, (size_t)n * 2 * kD), *g = scratch(g_, (size_t)(n + 4) * kD), *d = scratch(d_, TD);
        ProfScope ps_pw(P_CONVPW);
        mul(L.pw1, h, a);
        // g rows: 4 zero rows (left padding) then the n frames
        std::fill(g, g + 4 * kD, 0.f);
        par([&](int t0, int t1) {
            for (int t = t0; t < t1; t++) {
                float *gt = &g[(size_t)(t + 4) * kD];
                memcpy(gt, &a[(size_t)t * 2 * kD + kD], kD * 4);
                sigmoid_inplace(gt, kD);
                const float *av = &a[(size_t)t * 2 * kD];
                for (int ch = 0; ch < kD; ch += 4) vst1q_f32(gt + ch, vmulq_f32(vld1q_f32(gt + ch), vld1q_f32(av + ch)));
            }
        });
        // depthwise k9 over g rows t..t+8 (g row r is frame r - 4; rows >= n + 4 are right padding)
        double tdw = g_prof_on ? prof_now() : 0;
        input(L.pw2, kD, d, [&](int t, float *dt) {
            memcpy(dt, L.dw_b.data(), kD * 4);
            for (int j = 0; j < kConvK && t + j < n + 4; j++) {
                const float *gr = &g[(size_t)(t + j) * kD];
                const float *wj = &L.dw_wt[(size_t)j * kD];
                for (int ch = 0; ch < kD; ch += 4) vst1q_f32(dt + ch, vfmaq_f32(vld1q_f32(dt + ch), vld1q_f32(gr + ch), vld1q_f32(wj + ch)));
            }
            silu_inplace(dt, kD);
        });
        if (g_prof_on) { double dt = prof_now() - tdw; g_prof[P_CONVDW] += dt; g_prof[P_CONVPW] -= dt; }
        mul(L.pw2, d, y);
    }
    ff(true, L.ln_ff2_w, L.ln_ff2_b, L.ff2_1, L.ff2_2);
    ProfScope ps_out(P_LN);
    par([&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            resid_ln(true, L.ln_out_w, L.ln_out_b)(t, &h[(size_t)t * kD]);
            memcpy(x + (size_t)t * kD, &h[(size_t)t * kD], kD * 4);
        }
    });
}

void Encoder::layers(float *x, int n, const std::atomic<bool> *cancel) const {
    if (n - 1 > kPosMax) throw std::runtime_error("encoder: " + std::to_string(n) + " frames is more than the " + std::to_string(kPosMax + 1) + " (60 s) the position table covers");
    for (int l = 0; l < kLayers; l++) {
        if (cancel && cancel->load(std::memory_order_relaxed)) throw Cancelled();
        layer(l, x, n);
    }
}

void Encoder::forward(const float *feats, int M, std::vector<float> &out, int &T, const std::atomic<bool> *cancel) const {
    T = down(down(down(M)));
    if (T - 1 > kPosMax) throw std::runtime_error("encoder: audio longer than 60 s (" + std::to_string(T) + " frames)");
    out.resize((size_t)T * kD);
    struct Release { const Encoder &e; int n; ~Release() { e.release_scratch(n); } } rel{*this, T};
    { ProfScope ps(P_SUB); subsample(feats, M, 0, T, out.data()); }
    layers(out.data(), T, cancel);
}

// The buffers stay for the next utterance, except after one over 30 s (375 frames), so that a
// long utterance does not hold its memory (about 180 MB at 60 s) for good.
void Encoder::release_scratch(int n) const {
    if (n <= 375) return;
    for (auto *v : {&s1_, &sub_wt_, &d2_, &s2_, &d3_, &s3_, &flat_, &h_, &f_, &y_, &qkv_, &att_, &a_, &g_, &d_}) std::vector<float>().swap(*v);
}

// ---------------------------------------------------------------- decoder

void Decoder::lstm(int token, const float *h0, const float *c0, float *h1, float *c1) const {
    ProfScope ps(P_LSTM);
    float xh[1280], z[2560];
    memcpy(xh, &w_.embed[(size_t)token * kPred], kPred * 4);
    for (int l = 0; l < 2; l++) {
        const float *cp = c0 + l * kPred;
        memcpy(xh + kPred, h0 + l * kPred, kPred * 4);
        w_.lstm[l].apply(xh, 1, z, c_);
        float *hn = h1 + l * kPred, *cn = c1 + l * kPred;
        for (int j = 0; j < kPred; j++) {
            float i = sigmoidf(z[j]), f = sigmoidf(z[kPred + j]), g = std::tanh(z[2 * kPred + j]), o = sigmoidf(z[3 * kPred + j]);
            cn[j] = f * cp[j] + i * g;
            hn[j] = o * std::tanh(cn[j]);
        }
        memcpy(xh, hn, kPred * 4);
    }
}

void Decoder::predict(int token, const float *h0, const float *c0, PredState &out) const {
    lstm(token, h0, c0, out.h, out.c);
    w_.j_pred.apply(out.h + kPred, 1, out.gproj, c_);
}

void Decoder::project(const float *enc, int n, float *fproj) const { w_.j_enc.apply(enc, n, fproj, c_); }

// Greedy TDT. While no token is emitted the prediction state is fixed, so the joint rows of the
// next kWin frames are computed in one pass over the joint weights (rows are computed exactly as
// one at a time); a token invalidates them. The prediction states come from the last decode
// while the tokens agree with it; then the pass also computes the rows of the next kNext frames
// for the state after the token the last decode emitted next, and if that token comes, its rows
// are ready (the same rows a pass of their own would give).
void Decoder::run(TdtState &st, const float *fproj, int f0, int end) const {
    constexpr int kWin = 4, kNext = 8;
    auto use = [&](const PredState &ps) {
        memcpy(st.hn, ps.h, sizeof st.hn); memcpy(st.cn, ps.c, sizeof st.cn); memcpy(st.gproj, ps.gproj, sizeof st.gproj);
    };
    if (!st.started) {
        if (!start_ok_) { predict(kBlank, st.h, st.c, start_); start_ok_ = true; }   // from the zero state
        use(start_);
        st.started = true;
    }
    std::vector<float> hid((size_t)(kWin + kNext) * kPred), z((size_t)(kWin + kNext) * kJoint);
    int w0 = -1, wn = 0;   // window: frames [w0, w0 + wn) in rows zr0..
    int nn = 0, zr0 = 0;   // rows wn.. hold frames [w0, w0 + nn) for the predicted next state
    auto rows = [&](int r0, int n, const float *gp) {
        for (int r = 0; r < n; r++) {
            const float *ft = &fproj[(size_t)(w0 + r - f0) * kPred];
            float *hr = &hid[(size_t)(r0 + r) * kPred];
            for (int i = 0; i < kPred; i++) hr[i] = std::max(ft[i] + gp[i], 0.f);
        }
    };
    while (st.t < end) {
        if (st.t < f0) throw std::runtime_error("decoder: frame before the projected range");
        if (w0 < 0 || st.t >= w0 + wn) {
            ProfScope ps(P_JOINT);
            w0 = st.t; wn = std::min(kWin, end - st.t); zr0 = 0;
            const size_t k = st.tokens.size();
            nn = st.cached && k < cache_tok_.size() ? std::min(kNext, end - st.t) : 0;
            rows(0, wn, st.gproj);
            if (nn) rows(wn, nn, cache_st_[k].gproj);
            w_.j_out.apply(hid.data(), wn + nn, z.data(), c_);
        }
        const float *zr = &z[(size_t)(zr0 + st.t - w0) * kJoint];
        int tok = 0; for (int i = 1; i <= kBlank; i++) if (zr[i] > zr[tok]) tok = i;
        int dur = 0; for (int i = 1; i < 5; i++) if (zr[kBlank + 1 + i] > zr[kBlank + 1 + dur]) dur = i;
        if (tok != kBlank) {
            memcpy(st.h, st.hn, sizeof st.h); memcpy(st.c, st.cn, sizeof st.c);
            const size_t k = st.tokens.size();
            st.tokens.push_back(tok); st.emitted++;
            st.cached = st.cached && k < cache_tok_.size() && cache_tok_[k] == tok;
            if (st.cached) st.states.push_back(cache_st_[k]);
            else { st.states.emplace_back(); predict(tok, st.h, st.c, st.states.back()); }
            use(st.states.back());
            if (st.cached && nn) { zr0 = wn; wn = nn; nn = 0; }   // the predicted token: its rows are ready
            else w0 = -1;
        }
        if (dur > 0) { st.t += dur; st.emitted = 0; }
        else if (tok == kBlank || st.emitted == 10) { st.t += 1; st.emitted = 0; }
    }
}

std::vector<int> Decoder::greedy(const float *enc, int valid) const {
    if (valid <= 0) return {};
    std::vector<float> fproj((size_t)valid * kPred);
    project(enc, valid, fproj.data());
    TdtState st;
    run(st, fproj.data(), 0, valid);
    cache_tok_ = st.tokens;
    cache_st_.swap(st.states);
    return cache_tok_;
}

}  // namespace stt
