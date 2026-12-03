#include "g4/model.h"

#include <arm_neon.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>

#include "gguf.h"
#include "threadpool.h"
#include "weightfile.h"
#include "attention.h"

namespace g4 {

namespace {
inline float h2f(uint16_t h) { __fp16 v; memcpy(&v, &h, 2); return (float)v; }
inline uint16_t f2h(float f) { __fp16 v = (__fp16)f; uint16_t h; memcpy(&h, &v, 2); return h; }
inline float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

void quantize_row_q8_0(const float *x, uint8_t *dst, int K) {
    for (int b = 0; b < K / 32; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = std::max(amax, fabsf(x[b * 32 + j]));
        float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        uint16_t h = f2h(d); memcpy(dst + b * 34, &h, 2);
        int8_t *q = (int8_t *)(dst + b * 34 + 2);
        for (int j = 0; j < 32; j++) q[j] = (int8_t)lrintf(x[b * 32 + j] * id);
    }
}

inline void split(int n, int tid, int nth, int &a, int &b) {
    a = (int)((int64_t)n * tid / nth);
    b = (int)((int64_t)n * (tid + 1) / nth);
}
}  // namespace

struct Model::Scratch {
    int B;
    std::vector<float> x, h, qkv, attn, tmp, ffg, ffu, ple, pleproj, g256;
    std::vector<int8_t> aq;
    std::vector<float> ad, ad8;
    std::vector<int32_t> asum;
    std::vector<float> ad2, ac3;
    std::vector<ActQ> act;
    std::vector<float> rope_cs;            // [B][2 types][2 (cos,sin)][128]
    std::vector<std::vector<float>> scores; // per thread
    std::vector<float> part_o, part_ml;    // partial attention results (chunked)
    std::vector<std::vector<float>> tpart_o, tpart_ml;  // per-thread partials
    std::vector<float> logits;             // screen logits, kVocab
    std::vector<std::vector<std::pair<float, int32_t>>> topk; // per thread
    struct Unit { int len, ja, row, c; };  // an attention chunk of a spread row
    std::vector<std::vector<Unit>> plan;    // per thread (each makes the same plan)
    static constexpr int kMaxK = 12288;
    Scratch(int B_, int ctx, int nthreads) : B(B_) {
        x.resize((size_t)B * kEmbd); h.resize((size_t)B * kEmbd); tmp.resize((size_t)B * kEmbd);
        qkv.resize((size_t)B * (4096 + 1024)); attn.resize((size_t)B * 4096);
        ffg.resize((size_t)B * 6144 + 12288); ffu.resize((size_t)B * 6144 + 12288);
        ple.resize((size_t)B * kLayers * kPle); pleproj.resize((size_t)B * kLayers * kPle);
        g256.resize((size_t)B * kPle);
        aq.resize((size_t)B * kMaxK); ad.resize((size_t)B * kMaxK / 32); ad8.resize((size_t)B * kMaxK / 32); asum.resize((size_t)B * kMaxK / 32);
        ad2.resize((size_t)B * kMaxK / 32); ac3.resize((size_t)B * kMaxK / 32);
        act.resize(B);
        for (int t = 0; t < B; t++) {
            const size_t o = (size_t)t * kMaxK / 32;
            act[t] = ActQ{aq.data() + (size_t)t * kMaxK, ad.data() + o, ad8.data() + o, asum.data() + o, ad2.data() + o, ac3.data() + o};
        }
        rope_cs.resize((size_t)B * 2 * 2 * 128);
        scores.resize(nthreads); for (auto &s : scores) s.resize((size_t)(ctx + 16) * kHeads);
        const int maxc = ctx / 256 + 2;
        part_o.resize((size_t)kMaxOut * maxc * 4096); part_ml.resize((size_t)kMaxOut * maxc * 16);
        tpart_o.resize(nthreads); tpart_ml.resize(nthreads);
        for (int i = 0; i < nthreads; i++) { tpart_o[i].resize((size_t)maxc * 4096); tpart_ml[i].resize((size_t)maxc * 16); }
        logits.resize((size_t)kVocab * kMaxOut);
        topk.resize((size_t)nthreads * kMaxOut);
        plan.resize(nthreads); for (auto &p : plan) p.reserve((size_t)kMaxOut * maxc);
    }
};

Model::Model(const std::string &path, ThreadPool &pool, const ModelOptions &opt) : pool_(pool), opt_(opt) {
    if (pool.size() > kMaxOut) throw std::runtime_error("at most 8 threads");  // few-token attention path sizes
    if (opt_.ctx < 64 || opt_.ctx > 131072) throw std::runtime_error("ctx must be 64..131072");
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".g4w") == 0) {
        wf_ = std::make_unique<WeightFile>(path);
        load(*wf_);
        owns_ = false;
    } else {
        gguf_ = std::make_unique<Gguf>(path);
        load(*gguf_);
    }
    init_rope();
    for (int l = 0; l < kKvLayers; l++) {
        K_[l] = (uint16_t *)calloc((size_t)opt_.ctx * head_dim(l), 2);
        V_[l] = (uint16_t *)calloc((size_t)opt_.ctx * head_dim(l), 2);
    }
    s_ = std::make_unique<Scratch>(opt_.max_batch, opt_.ctx, pool_.size());
    ple_cap_ = std::max(0, opt_.ple_cache);
    ple_rows_.resize((size_t)ple_cap_ * kLayers * kPle);
    ple_tok_of_.assign(ple_cap_, -1);
    ple_used_.assign(ple_cap_, 0);
    hfinal_.resize((size_t)kEmbd * kMaxOut);
}

Model::~Model() {
    if (getenv("G4_PROFILE")) print_profile();
    for (int l = 0; l < kKvLayers; l++) { free(K_[l]); free(V_[l]); }
    if (!owns_) return;
    for (auto &L : L_) {
        for (Q4Mat *m : {&L.wqkv, &L.wo, &L.wgate, &L.wup, &L.wdown, &L.winp_gate, &L.wproj}) free(m->data);
    }
    free(lm_screen_.data);
    free(lm_screen2_.data);
}

void Model::load(const Gguf &g) {
    auto f32 = [&](const std::string &n) { auto &t = g.need(n); if (t.type != GGML_F32) throw std::runtime_error(n + ": not f32"); return (const float *)t.data; };
#ifdef G4_RESEARCH
    // research (0008, rejected): 8-bit block scales per row, simulated on the Q4_0 scales
    static const bool sim8 = getenv("G4_SIM_SCALE8") != nullptr;
    auto sim_scales = [&](uint8_t *src, int N, int K) {
        const int nb = K / 32;
        for (int r = 0; r < N; r++) {
            float S = 0;
            for (int b = 0; b < nb; b++) { uint16_t h; memcpy(&h, src + ((size_t)r * nb + b) * 18, 2); S = std::max(S, fabsf(h2f(h))); }
            for (int b = 0; b < nb; b++) {
                uint8_t *p = src + ((size_t)r * nb + b) * 18;
                uint16_t h; memcpy(&h, p, 2);
                float d = h2f(h), q = S ? roundf(d / S * 127.f) : 0;
                h = f2h(q / 127.f * S); memcpy(p, &h, 2);
            }
        }
    };
#endif
    auto q4 = [&](const std::string &n, Q4Mat &m) {
        auto &t = g.need(n);
        if (t.type != GGML_Q4_0) throw std::runtime_error(n + ": expected Q4_0");
#ifdef G4_RESEARCH
        if (sim8) {
            std::vector<uint8_t> c(t.data, t.data + t.nbytes);
            sim_scales(c.data(), (int)t.ne[1], (int)t.ne[0]);
            repack_q4_0(c.data(), (int)t.ne[1], (int)t.ne[0], m);
            return;
        }
#endif
        repack_q4_0(t.data, (int)t.ne[1], (int)t.ne[0], m);
    };
    // per-layer tensors, repacked in parallel (an exception must not leave a job: a worker's would
    // end the process, and this thread's would leave the others at work on what is gone)
    std::exception_ptr failed;
    std::mutex failed_m;
    pool_.run(pool_.size(), [&](int tid, int nth) {
        for (int l = tid; l < kLayers; l += nth) try {
            LayerW &L = L_[l];
            std::string p = "blk." + std::to_string(l) + ".";
            if (l < kKvLayers) {
                // concatenate q, k, v rows (same K) in GGUF layout, then repack once
                auto &tq = g.need(p + "attn_q.weight"), &tk = g.need(p + "attn_k.weight"), &tv = g.need(p + "attn_v.weight");
                std::vector<uint8_t> cat(tq.nbytes + tk.nbytes + tv.nbytes);
                memcpy(cat.data(), tq.data, tq.nbytes);
                memcpy(cat.data() + tq.nbytes, tk.data, tk.nbytes);
                memcpy(cat.data() + tq.nbytes + tk.nbytes, tv.data, tv.nbytes);
#ifdef G4_RESEARCH
                if (sim8) sim_scales(cat.data(), (int)(tq.ne[1] + tk.ne[1] + tv.ne[1]), (int)tq.ne[0]);
#endif
                repack_q4_0(cat.data(), (int)(tq.ne[1] + tk.ne[1] + tv.ne[1]), (int)tq.ne[0], L.wqkv);
                L.k_norm = f32(p + "attn_k_norm.weight");
            } else {
                q4(p + "attn_q.weight", L.wqkv);
                L.k_norm = nullptr;
            }
            q4(p + "attn_output.weight", L.wo);
            q4(p + "ffn_gate.weight", L.wgate);
            q4(p + "ffn_up.weight", L.wup);
            q4(p + "ffn_down.weight", L.wdown);
            q4(p + "inp_gate.weight", L.winp_gate);
            q4(p + "proj.weight", L.wproj);
            L.attn_norm = f32(p + "attn_norm.weight");
            L.q_norm = f32(p + "attn_q_norm.weight");
            L.post_attn_norm = f32(p + "post_attention_norm.weight");
            L.ffn_norm = f32(p + "ffn_norm.weight");
            L.post_ffw_norm = f32(p + "post_ffw_norm.weight");
            L.post_norm = f32(p + "post_norm.weight");
            L.out_scale = *f32(p + "layer_output_scale.weight");
        } catch (...) {
            std::lock_guard<std::mutex> lk(failed_m);
            if (!failed) failed = std::current_exception();
            return;
        }
    });
    if (failed) std::rethrow_exception(failed);
    auto &te = g.need("token_embd.weight");
    if (te.type != GGML_Q8_0) throw std::runtime_error("token_embd: expected Q8_0");
    tok_embd_ = Q8Mat{(int)te.ne[1], (int)te.ne[0], te.data};
    // 4-bit screening copy of the LM head
    {
        const int N = kVocab, K = kEmbd;
        std::vector<uint8_t> q4buf((size_t)N * K / 32 * 18);
        pool_.run(pool_.size(), [&](int tid, int nth) {
            std::vector<float> row(K);
            int a, b; split(N, tid, nth, a, b);
            for (int r = a; r < b; r++) {
                dequant_row_q8_0(te.data + tok_embd_.row_bytes() * r, row.data(), K);
                quantize_row_q4_0(row.data(), q4buf.data() + (size_t)r * K / 32 * 18, K);
            }
        });
        repack_q4_0(q4buf.data(), N, K, lm_screen_);
        // 2-bit screen, built in row slices
        lm_screen2_.N = N; lm_screen2_.K = K;
        lm_screen2_.data = (uint8_t *)aligned_alloc(64, lm_screen2_.group_bytes() * (N / 4));
        pool_.run(pool_.size(), [&](int tid, int nth) {
            int a, b; split(N / 4, tid, nth, a, b);
            std::vector<float> rows((size_t)4 * K);
            for (int g = a; g < b; g++) {
                for (int r = 0; r < 4; r++) dequant_row_q8_0(te.data + tok_embd_.row_bytes() * (4 * g + r), rows.data() + (size_t)r * K, K);
                Q2Mat one; quantize_q2_rows(rows.data(), 4, K, one);
                memcpy(lm_screen2_.data + lm_screen2_.group_bytes() * g, one.data, lm_screen2_.group_bytes());
                free(one.data);
            }
        });
    }
    auto &pt = g.need("per_layer_token_embd.weight");
    if (pt.type != GGML_Q4_0 || pt.ne[0] != kLayers * kPle) throw std::runtime_error("per_layer_token_embd");
    ple_tok_ = pt.data;
    auto &pp = g.need("per_layer_model_proj.weight");
    if (pp.type != GGML_BF16) throw std::runtime_error("per_layer_model_proj: expected BF16");
    {
        const int N = (int)pp.ne[1], K = (int)pp.ne[0];
        ple_proj_buf_.resize((size_t)N * K / 32 * 34);
        std::vector<float> row(K);
        const uint16_t *src = (const uint16_t *)pp.data;
        for (int r = 0; r < N; r++) {
            for (int k = 0; k < K; k++) row[k] = bf2f(src[(size_t)r * K + k]);
            quantize_row_q8_0(row.data(), ple_proj_buf_.data() + (size_t)r * K / 32 * 34, K);
        }
        ple_proj_ = Q8Mat{N, K, ple_proj_buf_.data()};
    }
    ple_norm_ = f32("per_layer_proj_norm.weight");
    out_norm_ = f32("output_norm.weight");
}

void Model::init_rope() {
    inv_freq_swa_.resize(128);
    for (int i = 0; i < 128; i++) inv_freq_swa_[i] = (float)pow(10000.0, -2.0 * i / 256.0);
    inv_freq_full_.resize(64);
    for (int i = 0; i < 64; i++) inv_freq_full_[i] = (float)pow(1e6, -2.0 * i / 512.0);
}

static double *g_acc_ph = nullptr; static int *g_calls = nullptr;
void Model::print_profile() {
    if (!g_acc_ph) return;
    const char *names[] = {"embed+ple", "norm+qkv", "q/kv+attn", "o-proj", "gate/up", "down", "ple-blk", "end", "lm-head"};
    double tot = 0; for (int i = 0; i < 9; i++) tot += g_acc_ph[i];
    fprintf(stderr, "profile over %d forwards (ms per forward):", *g_calls);
    for (int i = 0; i < 9; i++) fprintf(stderr, " %s %.2f", names[i], g_acc_ph[i] / *g_calls);
    fprintf(stderr, " | total %.2f\n", tot / *g_calls);
    fprintf(stderr, "PLE rows all kept in %ld forwards, not in %ld\n", ple_hits_, ple_misses_);
}

static const char *kMatNames[] = {"wqkv", "wo", "wgate", "wup", "wdown", "winp_gate", "wproj"};
static Q4Mat *mats_of(LayerW &L, int i) {
    Q4Mat *m[] = {&L.wqkv, &L.wo, &L.wgate, &L.wup, &L.wdown, &L.winp_gate, &L.wproj};
    return m[i];
}

void Model::save(WeightWriter &w) const {
    for (int l = 0; l < kLayers; l++) {
        LayerW &L = const_cast<LayerW &>(L_[l]);
        std::string p = "blk." + std::to_string(l) + ".";
        for (int i = 0; i < 7; i++) {
            Q4Mat *m = mats_of(L, i);
            w.add(p + kMatNames[i], m->data, m->group_bytes() * (m->N / 4), m->N, m->K);
        }
        auto vec = [&](const char *n, const float *v, int len) { if (v) w.add(p + n, v, len * sizeof(float), len); };
        vec("attn_norm", L.attn_norm, kEmbd);
        vec("q_norm", L.q_norm, head_dim(l));
        vec("k_norm", L.k_norm, head_dim(l));
        vec("post_attn_norm", L.post_attn_norm, kEmbd);
        vec("ffn_norm", L.ffn_norm, kEmbd);
        vec("post_ffw_norm", L.post_ffw_norm, kEmbd);
        vec("post_norm", L.post_norm, kEmbd);
        vec("out_scale", &L.out_scale, 1);
    }
    w.add("tok_embd", tok_embd_.data, tok_embd_.row_bytes() * tok_embd_.N, tok_embd_.N, tok_embd_.K);
    w.add("lm_screen", lm_screen_.data, lm_screen_.group_bytes() * (lm_screen_.N / 4), lm_screen_.N, lm_screen_.K);
    if (lm_screen2_.data) w.add("lm_screen2", lm_screen2_.data, lm_screen2_.group_bytes() * (lm_screen2_.N / 4), lm_screen2_.N, lm_screen2_.K);
    w.add("ple_tok", ple_tok_, (size_t)kVocab * (kLayers * kPle / 32 * 18), kVocab, kLayers * kPle);
    w.add("ple_proj", ple_proj_.data, ple_proj_.row_bytes() * ple_proj_.N, ple_proj_.N, ple_proj_.K);
    w.add("ple_norm", ple_norm_, kPle * sizeof(float), kPle);
    w.add("out_norm", out_norm_, kEmbd * sizeof(float), kEmbd);
}

void Model::load(const WeightFile &w) {
    auto q4 = [&](const std::string &n, Q4Mat &m) {
        const Blob &b = w.get(n);
        m.N = b.meta[0]; m.K = b.meta[1]; m.data = const_cast<uint8_t *>(b.data);
        if (b.size != m.group_bytes() * (m.N / 4)) throw std::runtime_error(n + ": size mismatch");
    };
    auto vec = [&](const std::string &n) { return (const float *)w.get(n).data; };
    for (int l = 0; l < kLayers; l++) {
        LayerW &L = L_[l];
        std::string p = "blk." + std::to_string(l) + ".";
        for (int i = 0; i < 7; i++) q4(p + kMatNames[i], *mats_of(L, i));
        L.attn_norm = vec(p + "attn_norm");
        L.q_norm = vec(p + "q_norm");
        L.k_norm = l < kKvLayers ? vec(p + "k_norm") : nullptr;
        L.post_attn_norm = vec(p + "post_attn_norm");
        L.ffn_norm = vec(p + "ffn_norm");
        L.post_ffw_norm = vec(p + "post_ffw_norm");
        L.post_norm = vec(p + "post_norm");
        L.out_scale = *vec(p + "out_scale");
    }
    const Blob &te = w.get("tok_embd");
    tok_embd_ = Q8Mat{te.meta[0], te.meta[1], te.data};
    q4("lm_screen", lm_screen_);
    if (w.has("lm_screen2")) {
        const Blob &b = w.get("lm_screen2");
        lm_screen2_.N = b.meta[0]; lm_screen2_.K = b.meta[1]; lm_screen2_.data = const_cast<uint8_t *>(b.data);
    }
    ple_tok_ = w.get("ple_tok").data;
    const Blob &pp = w.get("ple_proj");
    ple_proj_ = Q8Mat{pp.meta[0], pp.meta[1], pp.data};
    ple_norm_ = vec("ple_norm");
    out_norm_ = vec("out_norm");
}

void Model::forward(const int32_t *toks, int n, int pos0, int n_out, Candidates *out, int nth, const MoreRows *more) {
    if (pos0 + n > opt_.ctx) throw std::runtime_error("context full");
    if (n_out > n || n_out > kMaxOut) throw std::runtime_error("forward: bad n_out");
    for (int i = 0; i < n; i += opt_.max_batch) {
        int m = std::min(opt_.max_batch, n - i);
        bool last = i + m == n;
        if (last && n_out > m) throw std::runtime_error("forward: n_out spans chunks");
        forward_chunk(toks + i, m, pos0 + i, last ? n_out : 0, last ? out : nullptr, nth, last ? more : nullptr);
    }
}

static inline void rope_apply(float *v, int hd, int nrot, const float *cs) {
    // NeoX: pairs (i, i + hd/2) for i < nrot; cs = [cos[0..nrot), sin[0..nrot)]
    const int half = hd / 2;
    for (int i = 0; i < nrot; i += 4) {
        float32x4_t x0 = vld1q_f32(v + i), x1 = vld1q_f32(v + i + half);
        float32x4_t c = vld1q_f32(cs + i), s = vld1q_f32(cs + 128 + i);
        vst1q_f32(v + i, vfmsq_f32(vmulq_f32(x0, c), x1, s));
        vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x0, s), x1, c));
    }
}

void Model::forward_chunk(const int32_t *toks, int n, int pos0, int n_out, Candidates *out, int nth, const MoreRows *more) {
    Scratch &S = *s_;
    const float eps = 1e-6f;
    const float emb_scale = sqrtf((float)kEmbd);
    // rope tables per token (computed on the calling thread; tiny)
    for (int t = 0; t < n; t++) {
        float *cs = S.rope_cs.data() + (size_t)t * 512;
        const double p = pos0 + t;
        for (int i = 0; i < 128; i++) { double a = p * inv_freq_swa_[i]; cs[i] = (float)cos(a); cs[128 + i] = (float)sin(a); }
        for (int i = 0; i < 64; i++) { double a = p * inv_freq_full_[i]; cs[256 + i] = (float)cos(a); cs[256 + 128 + i] = (float)sin(a); }
    }
    static const bool prof = getenv("G4_PROFILE") != nullptr;
    static double acc_ph[16]; static int calls = 0;
    g_acc_ph = acc_ph; g_calls = &calls; calls++;
    auto tnow = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    // a forward of few tokens whose PLE rows are all kept skips the PLE projection (decision 0027)
    int slot[kMaxOut] = {};
    bool ple_hit = ple_cap_ > 0 && n <= kMaxOut;
    for (int t = 0; ple_hit && t < n; t++) {
        auto it = ple_slot_.find(toks[t]);
        if (it == ple_slot_.end()) ple_hit = false;
        else slot[t] = it->second;
    }
    if (ple_cap_ > 0) { if (ple_hit) ple_hits_++; else ple_misses_++; }
    pool_.run(nth, [&](int tid, int nth) {
        double tp = prof && tid == 0 ? tnow() : 0;
        auto ph = [&](int k) { if (prof && tid == 0) { double t = tnow(); acc_ph[k] += t - tp; tp = t; } };
        int ta = 0, tb = 0;
        // memory-bound single-token GEMVs may use fewer threads than the compute-bound parts
        // threads that stream weights for a matmul over nt_rows tokens (measured, research/microbench/gemm_bw.cpp):
        // 1-2 tokens saturate DRAM with 2 threads, up to 4 tokens with 3, more need all
        auto threads_for = [&](int nt_rows) {
            int g = nth;
            if (opt_.gemv_threads > 0) g = nt_rows <= 2 ? opt_.gemv_threads : nt_rows <= 4 ? opt_.gemv_threads + 1 : nth;
            return std::min(g, nth);
        };
        // fn(a, b) for this thread's row groups of a weight matrix. 1-2 rows (decode) and prefill
        // batches: one contiguous range per thread. 3 to kMaxOut rows (a speculative verify):
        // chunks of 16 row groups dealt round-robin, so the threads' reads form one roughly
        // sequential stream (contiguous thirds cost about 7 % at 3 threads). Every row group is
        // computed by one thread with the same code either way, so the result is bitwise the same.
        auto wrun = [&](int groups, int nt_rows, auto &&fn) {
            const int g = threads_for(nt_rows);
            if (tid >= g) return;
            if (nt_rows < 3 || nt_rows > kMaxOut) { int a, b; split(groups, tid, g, a, b); fn(a, b); return; }
            constexpr int kChunkGroups = 16;
            for (int c = tid * kChunkGroups; c < groups; c += g * kChunkGroups) fn(c, std::min(groups, c + kChunkGroups));
        };
        // ---- embeddings + PLE inputs
        for (int t = tid; t < n; t += nth) {
            float *x = S.x.data() + (size_t)t * kEmbd;
            dequant_row_q8_0(tok_embd_.data + tok_embd_.row_bytes() * toks[t], x, kEmbd);
            for (int i = 0; i < kEmbd; i++) x[i] *= emb_scale;
            quantize_act(x, kEmbd, S.act[t]);
            if (ple_hit) { memcpy(S.ple.data() + (size_t)t * kLayers * kPle, ple_rows_.data() + (size_t)slot[t] * kLayers * kPle, sizeof(float) * kLayers * kPle); continue; }
            dequant_row_q4_0(ple_tok_ + (size_t)toks[t] * (kLayers * kPle / 32 * 18), S.ple.data() + (size_t)t * kLayers * kPle, kLayers * kPle);
        }
        pool_.barrier();
        if (!ple_hit) {
        {
            int ra, rb; split(kLayers * kPle, tid, nth, ra, rb);
            gemm_q8(ple_proj_, S.act.data(), n, S.pleproj.data(), kLayers * kPle, ra, rb);
        }
        pool_.barrier();
        for (int t = tid; t < n; t += nth) {
            float *pp = S.pleproj.data() + (size_t)t * kLayers * kPle;
            float *pl = S.ple.data() + (size_t)t * kLayers * kPle;
            const float ps = 1.f / emb_scale, r2 = 1.f / sqrtf(2.f);
            for (int l = 0; l < kLayers; l++) {
                float *a = pp + l * kPle, *b = pl + l * kPle;
                for (int i = 0; i < kPle; i++) a[i] *= ps;
                rmsnorm(a, ple_norm_, a, kPle, eps);
                for (int i = 0; i < kPle; i++) b[i] = (a[i] + b[i] * 16.f) * r2;
            }
        }
        pool_.barrier();
        }

        ph(0);
        for (int l = 0; l < kLayers; l++) {
            const LayerW &L = L_[l];
            const int t0 = l < kKvLayers ? 0 : n - n_out;
            if (l >= kKvLayers && n_out == 0) break;
            const int nt = n - t0;
            const int hd = head_dim(l), qdim = kHeads * hd;
            const int qkv_dim = L.wqkv.N;
            // attention norm + quantize
            for (int t = t0 + tid; t < n; t += nth) {
                float *h = S.h.data() + (size_t)t * kEmbd;
                rmsnorm(S.x.data() + (size_t)t * kEmbd, L.attn_norm, h, kEmbd, eps);
                quantize_act(h, kEmbd, S.act[t]);
            }
            pool_.barrier();
            wrun(L.wqkv.N / 4, nt, [&](int a, int b) {
                if (nt == 1) gemv_q4(L.wqkv, S.act[t0], S.qkv.data() + (size_t)t0 * 5120, a, b);
                else gemm_q4(L.wqkv, &S.act[t0], nt, S.qkv.data() + (size_t)t0 * 5120, 5120, a, b);
            });
            pool_.barrier();
            ph(1);
            (void)qkv_dim;
            // k/v: norm, rope, store (KV-owning layers)
            if (l < kKvLayers) {
                uint16_t *Kc = K_[l], *Vc = V_[l];
                for (int t = tid; t < n; t += nth) {
                    float *k = S.qkv.data() + (size_t)t * 5120 + qdim, *v = k + hd;
                    rmsnorm(k, L.k_norm, k, hd, eps);
                    rope_apply(k, hd, is_full(l) ? 64 : 128, S.rope_cs.data() + (size_t)t * 512 + (is_full(l) ? 256 : 0));
                    rmsnorm(v, nullptr, v, hd, eps);
                    uint16_t *kd = Kc + (size_t)(pos0 + t) * hd, *vd = Vc + (size_t)(pos0 + t) * hd;
                    for (int i = 0; i < hd; i += 4) {
                        vst1_u16(kd + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(k + i))));
                        vst1_u16(vd + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(v + i))));
                    }
                }
                pool_.barrier();
            }
            // q: norm + rope per (token, head)
            for (int w = tid; w < nt * kHeads; w += nth) {
                const int t = t0 + w / kHeads, hh = w % kHeads;
                float *q = S.qkv.data() + (size_t)t * 5120 + hh * hd;
                rmsnorm(q, L.q_norm, q, hd, eps);
                rope_apply(q, hd, is_full(l) ? 64 : 128, S.rope_cs.data() + (size_t)t * 512 + (is_full(l) ? 256 : 0));
            }
            pool_.barrier();
            attention(l, t0, nt, pos0, tid, nth);
            ph(2);
            pool_.barrier();
            for (int t = t0 + tid; t < n; t += nth) quantize_act(S.attn.data() + (size_t)t * 4096, qdim, S.act[t]);
            pool_.barrier();
            wrun(L.wo.N / 4, nt, [&](int a, int b) {
                if (nt == 1) gemv_q4(L.wo, S.act[t0], S.tmp.data() + (size_t)t0 * kEmbd, a, b);
                else gemm_q4(L.wo, &S.act[t0], nt, S.tmp.data() + (size_t)t0 * kEmbd, kEmbd, a, b);
            });
            pool_.barrier();
            ph(3);
            for (int t = t0 + tid; t < n; t += nth) {
                float *x = S.x.data() + (size_t)t * kEmbd, *a = S.tmp.data() + (size_t)t * kEmbd, *h = S.h.data() + (size_t)t * kEmbd;
                rmsnorm(a, L.post_attn_norm, a, kEmbd, eps);
                for (int i = 0; i < kEmbd; i++) x[i] += a[i];
                rmsnorm(x, L.ffn_norm, h, kEmbd, eps);
                quantize_act(h, kEmbd, S.act[t]);
            }
            pool_.barrier();
            // FFN
            const int fd = ffn_dim(l);
            float *G = S.ffg.data(), *U = S.ffu.data();
            wrun(fd / 4, nt, [&](int a, int b) {
                if (nt == 1) {
                    gemv_q4(L.wgate, S.act[t0], G, a, b);
                    gemv_q4(L.wup, S.act[t0], U, a, b);
                    gelu_tanh_mul(G + 4 * a, U + 4 * a, G + 4 * a, 4 * (b - a));
                } else {
                    gemm_q4(L.wgate, &S.act[t0], nt, G, fd, a, b);
                    gemm_q4(L.wup, &S.act[t0], nt, U, fd, a, b);
                    for (int t = 0; t < nt; t++) gelu_tanh_mul(G + (size_t)t * fd + 4 * a, U + (size_t)t * fd + 4 * a, G + (size_t)t * fd + 4 * a, 4 * (b - a));
                }
            });
            pool_.barrier();
            for (int t = tid; t < nt; t += nth) quantize_act(G + (size_t)t * fd, fd, S.act[t0 + t]);
            pool_.barrier();
            ph(4);
            wrun(L.wdown.N / 4, nt, [&](int a, int b) {
                if (nt == 1) gemv_q4(L.wdown, S.act[t0], S.tmp.data() + (size_t)t0 * kEmbd, a, b);
                else gemm_q4(L.wdown, &S.act[t0], nt, S.tmp.data() + (size_t)t0 * kEmbd, kEmbd, a, b);
            });
            pool_.barrier();
            ph(5);
            for (int t = t0 + tid; t < n; t += nth) {
                float *x = S.x.data() + (size_t)t * kEmbd, *f = S.tmp.data() + (size_t)t * kEmbd;
                rmsnorm(f, L.post_ffw_norm, f, kEmbd, eps);
                for (int i = 0; i < kEmbd; i++) x[i] += f[i];
                quantize_act(x, kEmbd, S.act[t]);
            }
            pool_.barrier();
            // per-layer embedding block
            wrun(kPle / 4, nt, [&](int a, int b) {
                if (nt == 1) gemv_q4(L.winp_gate, S.act[t0], S.g256.data() + (size_t)t0 * kPle, a, b);
                else gemm_q4(L.winp_gate, &S.act[t0], nt, S.g256.data() + (size_t)t0 * kPle, kPle, a, b);
            });
            pool_.barrier();
            for (int t = t0 + tid; t < n; t += nth) {
                float *g = S.g256.data() + (size_t)t * kPle;
                gelu_tanh_mul(g, S.ple.data() + (size_t)t * kLayers * kPle + l * kPle, g, kPle);
                quantize_act(g, kPle, S.act[t]);
            }
            pool_.barrier();
            wrun(kEmbd / 4, nt, [&](int a, int b) {
                if (nt == 1) gemv_q4(L.wproj, S.act[t0], S.tmp.data() + (size_t)t0 * kEmbd, a, b);
                else gemm_q4(L.wproj, &S.act[t0], nt, S.tmp.data() + (size_t)t0 * kEmbd, kEmbd, a, b);
            });
            pool_.barrier();
            for (int t = t0 + tid; t < n; t += nth) {
                float *x = S.x.data() + (size_t)t * kEmbd, *p = S.tmp.data() + (size_t)t * kEmbd;
                rmsnorm(p, L.post_norm, p, kEmbd, eps);
                for (int i = 0; i < kEmbd; i++) x[i] = (x[i] + p[i]) * L.out_scale;
            }
            pool_.barrier();
        }
        if (n_out == 0) { ph(7); return; }
        ph(7);
#ifdef G4_RESEARCH
        // research (0005): append the final hidden states for research/experiments/lm_screen.py
        static FILE *dump = [] {
            const char *path = getenv("G4_DUMP_H");
            FILE *f = path ? fopen(path, "ab") : nullptr;
            if (path && !f) perror(path);
            return f;
        }();
        if (tid == 0 && dump) {
            for (int r = 0; r < n_out; r++) {
                std::vector<float> hf(kEmbd);
                rmsnorm(S.x.data() + (size_t)(n - n_out + r) * kEmbd, out_norm_, hf.data(), kEmbd, eps);
                fwrite(hf.data(), 4, kEmbd, dump);
            }
            fflush(dump);
        }
#endif
        // ---- LM head: 4-bit screen over the vocabulary, exact Q8 rescoring of the best
        const int tl0 = n - n_out;
        for (int r = tid; r < n_out; r += nth) {
            float *hf = hfinal_.data() + (size_t)r * kEmbd;
            rmsnorm(S.x.data() + (size_t)(tl0 + r) * kEmbd, out_norm_, hf, kEmbd, eps);
            quantize_act(hf, kEmbd, S.act[tl0 + r]);
        }
        pool_.barrier();
        const int K = opt_.screen_k;
        // rows [r0, r1): screen, scan, merge and rescore. A row's candidates do not depend on the
        // other rows, nor on the threads: each thread keeps its best K under (value desc, id asc),
        // a total order, so the union holds the best K whatever the split.
        auto head = [&](int r0, int r1) {
            const int m = r1 - r0;
            int ra = 0, rb = 0;
            if (opt_.exact_head) {
                split(kVocab, tid, nth, ra, rb);
                for (int r = r0; r < r1; r++) gemv_q8(tok_embd_, S.act[tl0 + r], S.logits.data() + (size_t)r * kVocab, ra, rb);
            } else {
                split(kVocab / 4, tid, nth, ta, tb);
                float *Y = S.logits.data() + (size_t)r0 * kVocab;
                if (opt_.screen_bits == 2 && lm_screen2_.data) gemm_q2(lm_screen2_, &S.act[tl0 + r0], m, Y, kVocab, ta, tb);
                else if (m == 1) gemv_q4(lm_screen_, S.act[tl0 + r0], Y, ta, tb);
                else gemm_q4(lm_screen_, &S.act[tl0 + r0], m, Y, kVocab, ta, tb);
                ra = 4 * ta; rb = 4 * tb;
            }
            // each thread scans the rows it computed itself, so no barrier is needed here
            auto better = [](const std::pair<float, int32_t> &x, const std::pair<float, int32_t> &y) { return x.first > y.first || (x.first == y.first && x.second < y.second); };
            for (int r = r0; r < r1; r++) {
                auto &tk = S.topk[tid * kMaxOut + r];
                tk.clear();
                const float *lg = S.logits.data() + (size_t)r * kVocab;
                float thr = -INFINITY;
                for (int v = ra; v < rb; v++) {
                    float x = lg[v];
                    if ((int)tk.size() < K) { tk.emplace_back(x, v); std::push_heap(tk.begin(), tk.end(), better); if ((int)tk.size() == K) thr = tk.front().first; }
                    else if (x > thr) { std::pop_heap(tk.begin(), tk.end(), better); tk.back() = {x, v}; std::push_heap(tk.begin(), tk.end(), better); thr = tk.front().first; }
                }
            }
            pool_.barrier();
            if (opt_.exact_head && opt_.ppl_targets) {
                // log p(target) with the full softcapped distribution (evaluation only)
                for (int r = r0 + tid; r < r1; r += nth) {
                    const float *lg = S.logits.data() + (size_t)r * kVocab;
                    double mx = -1e30;
                    for (int v = 0; v < kVocab; v++) { double c = 30.0 * tanh(lg[v] / 30.0); if (c > mx) mx = c; }
                    double sum = 0;
                    for (int v = 0; v < kVocab; v++) sum += exp(30.0 * tanh(lg[v] / 30.0) - mx);
                    opt_.ppl_logprobs[r] = (float)(30.0 * tanh(lg[opt_.ppl_targets[r]] / 30.0) - mx - log(sum));
                }
                pool_.barrier();
            }
            for (int r = r0 + tid; r < r1; r += nth) {
                std::vector<std::pair<float, int32_t>> all;
                for (int i = 0; i < nth; i++) all.insert(all.end(), S.topk[i * kMaxOut + r].begin(), S.topk[i * kMaxOut + r].end());
                std::sort(all.begin(), all.end(), [](auto &x, auto &y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
                if ((int)all.size() > K) all.resize(K);
                const ActQ &a = S.act[tl0 + r];
                if (!opt_.exact_head)
                    for (auto &c : all) c.first = dot_q8_row(tok_embd_.data + tok_embd_.row_bytes() * c.second, a, kEmbd);
                for (auto &c : all) c.first = 30.f * tanhf(c.first / 30.f);
                std::sort(all.begin(), all.end(), [](auto &x, auto &y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
                out[r].top = std::move(all);
            }
        };
        if (!more || n_out == 1) {
            head(0, n_out);
        } else {
            // two phases: row 0 first (merged by thread 0); the other rows only if asked
            head(0, 1);
            if (tid == 0) more_rows_ = (*more)(out[0]);
            pool_.barrier();
            if (more_rows_) head(1, n_out);
            else for (int r = 1 + tid; r < n_out; r += nth) out[r].top.clear();
        }
        ph(8);
    });
    if (ple_cap_ > 0 && !ple_hit) {
        // keep the rows of this forward's tokens, the least recently used going first
        for (int t = 0; t < n; t++) {
            auto it = ple_slot_.find(toks[t]);
            int sl;
            if (it != ple_slot_.end()) sl = it->second;
            else {
                sl = 0;
                for (int k = 1; k < ple_cap_; k++) if (ple_used_[k] < ple_used_[sl]) sl = k;
                if (ple_tok_of_[sl] >= 0) ple_slot_.erase(ple_tok_of_[sl]);
                ple_tok_of_[sl] = toks[t]; ple_slot_[toks[t]] = sl;
                memcpy(ple_rows_.data() + (size_t)sl * kLayers * kPle, S.ple.data() + (size_t)t * kLayers * kPle, sizeof(float) * kLayers * kPle);
            }
            ple_used_[sl] = ++ple_clock_;
        }
    } else if (ple_hit) {
        for (int t = 0; t < n; t++) ple_used_[slot[t]] = ++ple_clock_;
    }
}

// Multi-query attention: the 8 query heads share one KV head, so every K/V row is loaded and
// converted once for all heads. Positions are cut into chunks at fixed multiples of kChunk
// (flash-decoding); every chunk yields (max, sum, unnormalized o) and the chunks are merged by
// one function in position order. The result is therefore bitwise the same however tokens are
// batched or threads assigned (speculative and eager paths stay exact).
void Model::attention(int l, int t0, int nt, int pos0, int tid, int nth) {
    Scratch &S = *s_;
    const int hd = head_dim(l);
    const int src = kv_source(l);
    const uint16_t *Kc = K_[src], *Vc = V_[src];
    const bool full = is_full(l);
    auto range = [&](int t, int &j0, int &p) { p = pos0 + t; j0 = full ? 0 : std::max(0, p - (kSwa - 1)); };
    auto n_chunks = [&](int j0, int p) { return p / kChunk - j0 / kChunk + 1; };
    auto chunk = [&](int j0, int p, int c, int &ja, int &jb) {
        int base = (j0 / kChunk + c) * kChunk;
        ja = std::max(j0, base); jb = std::min(p + 1, base + kChunk);
    };
    float *sc = S.scores[tid].data();
    // whole tokens per thread for the first nw rows, as many for every thread (in lockstep, so
    // the threads read the same K/V rows); partials in thread-local scratch
    const int nw = nt - nt % nth;
    {
        float *po = S.tpart_o[tid].data(), *pml = S.tpart_ml[tid].data();
        for (int i = tid; i < nw; i += nth) {
            const int t = t0 + i;
            int j0, p; range(t, j0, p);
            const int nc = n_chunks(j0, p);
            const float *q = S.qkv.data() + (size_t)t * 5120;
            for (int c = 0; c < nc; c++) {
                int ja, jb; chunk(j0, p, c, ja, jb);
                attn_chunk<kHeads>(q, Kc, Vc, hd, ja, jb, sc, po + (size_t)c * 4096, pml + c * 16);
            }
            attn_merge<kHeads>(nc, po, pml, hd, 4096, S.attn.data() + (size_t)t * 4096);
        }
    }
    const int nr = nt - nw;   // the rest (fewer than nth rows): their chunks spread over all threads
    if (nr == 0) return;
    int first[kMaxOut + 1], nu = 0;
    for (int i = 0; i < nr; i++) { int j0, p; range(t0 + nw + i, j0, p); first[i] = nu; nu += n_chunks(j0, p); }
    first[nr] = nu;
    // every thread makes the same plan: units by length (longest first; then by position, then
    // row), each to the least loaded thread. Which thread computes a chunk does not change it.
    auto &plan = S.plan[tid];
    plan.clear();
    for (int i = 0; i < nr; i++) {
        int j0, p; range(t0 + nw + i, j0, p);
        for (int c = 0; c < first[i + 1] - first[i]; c++) {
            int ja, jb; chunk(j0, p, c, ja, jb);
            plan.push_back({jb - ja, ja, i, c});
        }
    }
    std::sort(plan.begin(), plan.end(), [](const Scratch::Unit &x, const Scratch::Unit &y) {
        return x.len != y.len ? x.len > y.len : x.ja != y.ja ? x.ja < y.ja : x.row < y.row;
    });
    int load[kMaxOut] = {};
    for (const Scratch::Unit &un : plan) {
        int w = 0;
        for (int k = 1; k < nth; k++) if (load[k] < load[w]) w = k;
        load[w] += un.len;
        if (w != tid) continue;
        const int t = t0 + nw + un.row, u = first[un.row] + un.c;
        attn_chunk<kHeads>(S.qkv.data() + (size_t)t * 5120, Kc, Vc, hd, un.ja, un.ja + un.len, sc, S.part_o.data() + (size_t)u * 4096, S.part_ml.data() + u * 16);
    }
    pool_.barrier();
    // row nw + i is merged by thread i % nth, the thread that has row i of every phase (nw % nth == 0)
    for (int i = tid; i < nr; i += nth)
        attn_merge<kHeads>(first[i + 1] - first[i], S.part_o.data() + (size_t)first[i] * 4096, S.part_ml.data() + first[i] * 16, hd, 4096, S.attn.data() + (size_t)(t0 + nw + i) * 4096);
}

void Model::kv_remove(int a, int b, int n) {
    const int d = b - a;
    if (d <= 0) return;
    pool_.run(pool_.size(), [&](int tid, int nth) {
        for (int l = tid; l < kKvLayers; l += nth) {
            const int hd = head_dim(l);
            const int nrot = is_full(l) ? 64 : 128;
            const float *inv = is_full(l) ? inv_freq_full_.data() : inv_freq_swa_.data();
            std::vector<float> cs(256), k(hd);
            for (int i = 0; i < nrot; i++) { double ang = -(double)d * inv[i]; cs[i] = (float)cos(ang); cs[128 + i] = (float)sin(ang); }
            uint16_t *K = K_[l], *V = V_[l];
            for (int j = b; j < n; j++) {
                const uint16_t *ks = K + (size_t)j * hd;
                for (int i = 0; i < hd; i++) k[i] = h2f(ks[i]);
                rope_apply(k.data(), hd, nrot, cs.data());
                uint16_t *kd = K + (size_t)(j - d) * hd;
                for (int i = 0; i < hd; i++) kd[i] = f2h(k[i]);
                memmove(V + (size_t)(j - d) * hd, V + (size_t)j * hd, hd * 2);
            }
        }
    });
}

}  // namespace g4
