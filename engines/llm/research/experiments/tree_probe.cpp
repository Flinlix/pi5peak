// Probe for tree drafting: is a tree of drafts worth its verify cost against the chain?
// Runs a conversation greedily one token at a time (the exact output). Before each token is
// decoded, it builds the drafts each policy would verify (from the MTP drafter at that point),
// and after the reply it measures how deep each policy's drafts follow the real continuation.
// The verify cost of a forward with n rows is timed at the conversation's positions. From
// both it gives each policy's time to decode the first sentence of every reply, and all of it.
//
// usage: tree_probe model.g4w system.txt questions.txt [max_reply] [verify_threads] [chain_log]
// (verify_threads: the threads a verify forward is timed on, default 3 as in the pipeline;
// chain_log: a file for the drafter's chain of 7 at every token, its confidences and how deep
// it follows the reply, so that any chain policy can be replayed from it, decision 0017)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <queue>
#include <sstream>
#include <string>
#include <vector>
#include "g4/model.h"
#include "../../src/mtp.h"
#include "../../src/threadpool.h"
#include "../../src/tokenizer.h"
#include "../../src/weightfile.h"
using namespace g4;

constexpr int32_t BOS = 2, TURN = 105, END_TURN = 106, NL = 107, USER = 2364, MODEL = 4368, SYSTEM = 9731;
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Node { int parent; int32_t tok; int depth; };
struct Tree { std::vector<Node> nodes; int steps = 0; };   // node 0: the root (the token being decoded)

struct Policy {
    std::string name;
    bool tree;          // false: a chain of the drafter's best
    int budget;         // drafted tokens at most
    float p_min;        // chain: stop below this confidence; tree: drop a node below this path probability
    int branch;         // tree: children considered per expanded node
};

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: tree_probe model.g4w system.txt questions.txt [max_reply]\n"); return 2; }
    const int max_reply = argc > 4 ? atoi(argv[4]) : 120;
    const int vth = argc > 5 ? atoi(argv[5]) : 3;
    FILE *clog = argc > 6 ? fopen(argv[6], "w") : nullptr;
    if (argc > 6 && !clog) { perror(argv[6]); return 2; }
    ThreadPool pool(4);
    ModelOptions mo;
    Model m(argv[1], pool, mo);
    const WeightFile *wf = m.weight_file();
    if (!wf) { fprintf(stderr, "needs a .g4w\n"); return 2; }
    Tokenizer tok(*wf);
    Drafter dr(*wf, m);
    dr.set_threads(&pool, 3);
    auto read = [](const char *p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); std::string t = s.str(); while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back(); return t; };
    const std::string sys = read(argv[2]);
    std::vector<std::string> qs;
    { std::ifstream f(argv[3]); std::string l; while (std::getline(f, l)) if (!l.empty()) qs.push_back(l); }

    const std::vector<Policy> pol = {
        {"chain3 p0.5 (now)", false, 3, 0.5f, 1}, {"chain3", false, 3, 0.f, 1}, {"chain5 p0.3", false, 5, 0.3f, 1},
        {"chain7 p0.3", false, 7, 0.3f, 1}, {"chain7", false, 7, 0.f, 1},
        {"tree3", true, 3, 0.f, 3}, {"tree4", true, 4, 0.f, 3}, {"tree5", true, 5, 0.f, 3}, {"tree7", true, 7, 0.f, 3},
        {"tree7 p0.05", true, 7, 0.05f, 3}, {"tree5 p0.1", true, 5, 0.1f, 3},
    };
    const int np = (int)pol.size();
    // per policy: per reply, per generation step index i: the accepted depth and the tree size
    struct StepRec { std::vector<int> acc, size, steps; };
    std::vector<std::vector<StepRec>> rec(qs.size());
    std::vector<std::vector<int32_t>> replies(qs.size());
    int full7 = -1;
    for (int k = 0; k < (int)pol.size(); k++) if (pol[k].name == "chain7") full7 = k;
    std::vector<std::vector<std::vector<float>>> confs(qs.size());   // chain7: per token, per draft
    std::vector<int> first_sentence_len(qs.size());

    std::vector<int32_t> cache = {BOS, TURN, SYSTEM, NL};
    { auto s = tok.encode_text(sys); cache.insert(cache.end(), s.begin(), s.end()); }
    cache.insert(cache.end(), {END_TURN, NL, TURN, USER, NL});
    Candidates out[kMaxOut];
    int pos = 0;
    auto fwd = [&](const std::vector<int32_t> &t, int n_out) { m.forward(t.data(), (int)t.size(), pos, n_out, out, 4); pos += (int)t.size(); };
    fwd(cache, 0);
    std::vector<float> h(kEmbd), hh(kEmbd), h2(kEmbd);
    std::vector<std::pair<float, int32_t>> topk;
    for (size_t qi = 0; qi < qs.size(); qi++) {
        std::vector<int32_t> p = tok.encode_text(qs[qi]);
        p.insert(p.end(), {END_TURN, NL, TURN, MODEL, NL});
        fwd(p, 1);
        int32_t t = out[0].top[0].second;
        memcpy(h.data(), m.hidden(0), kEmbd * sizeof(float));
        std::vector<std::vector<Tree>> trees(np);
        auto &cf = confs[qi];
        std::vector<int32_t> &R = replies[qi];
        while ((int)R.size() < max_reply && t != END_TURN) {
            R.push_back(t);
            // the drafts each policy would verify with t, at position pos (KV < pos is in place)
            for (int k = 0; k < np; k++) {
                const Policy &P = pol[k];
                Tree tr; tr.nodes.push_back({-1, t, 0});
                if (!P.tree) {
                    hh = h;
                    int32_t last = t;
                    if (k == full7) cf.emplace_back();
                    for (int d = 0; d < P.budget; d++) {
                        float conf = 1.f;
                        int32_t x = dr.step(last, hh.data(), pos, h2.data(), &conf);
                        tr.steps++;
                        if (k == full7) cf.back().push_back(conf);
                        if (conf < P.p_min) break;
                        tr.nodes.push_back({(int)tr.nodes.size() - 1, x, d + 1});
                        hh.swap(h2);
                        last = x;
                        if (x == END_TURN) break;
                    }
                } else {
                    // best-first by path probability: expanding a node runs one drafter step
                    // on it (its token and its parent's hidden output) and offers its children
                    struct Cand { float p; int parent; int32_t tok; int hidx; };
                    auto cmp = [](const Cand &a, const Cand &b) { return a.p < b.p; };
                    std::priority_queue<Cand, std::vector<Cand>, decltype(cmp)> pq(cmp);
                    std::vector<std::vector<float>> hs;   // hidden outputs of expanded nodes
                    std::vector<float> pp = {1.f};         // path probability per node
                    auto expand = [&](int node, const float *hin) {
                        hs.emplace_back(kEmbd);
                        dr.step(tr.nodes[node].tok, hin, pos, hs.back().data(), nullptr, &topk, P.branch);
                        tr.steps++;
                        const int hidx = (int)hs.size() - 1;
                        for (auto &c : topk) pq.push({pp[node] * c.first, node, c.second, hidx});
                    };
                    expand(0, h.data());
                    while ((int)tr.nodes.size() - 1 < P.budget && !pq.empty()) {
                        Cand c = pq.top(); pq.pop();
                        if (c.p < P.p_min) break;
                        tr.nodes.push_back({c.parent, c.tok, tr.nodes[c.parent].depth + 1});
                        pp.push_back(c.p);
                        if ((int)tr.nodes.size() - 1 < P.budget && c.tok != END_TURN) {
                            const std::vector<float> hin = hs[c.hidx];   // the parent's hidden output
                            expand((int)tr.nodes.size() - 1, hin.data());
                        }
                    }
                }
                trees[k].push_back(std::move(tr));
            }
            fwd({t}, 1);
            t = out[0].top[0].second;
            memcpy(h.data(), m.hidden(0), kEmbd * sizeof(float));
        }
        // the cache as the session keeps it: the reply, then the close and the next user turn
        std::vector<int32_t> close = {END_TURN, NL, TURN, USER, NL};
        fwd(close, 0);
        // first sentence: up to the first piece with . ! ? (not right after a digit) or a newline
        int fs = (int)R.size();
        std::string txt;
        for (int i = 0; i < (int)R.size() && fs == (int)R.size(); i++) {
            const std::string pc = tok.piece(R[i]);
            for (char c : pc) {
                if ((c == '.' || c == '!' || c == '?' || c == '\n') && !txt.empty() && !isdigit((unsigned char)txt.back())) { fs = i + 1; break; }
                txt += c;
            }
        }
        first_sentence_len[qi] = fs;
        rec[qi].resize(np);
        for (int k = 0; k < np; k++) {
            for (size_t i = 0; i < R.size(); i++) {
                const Tree &tr = trees[k][i];
                int node = 0, depth = 0;
                for (size_t j = i + 1; j < R.size(); j++) {
                    int found = -1;
                    for (size_t c = 1; c < tr.nodes.size(); c++) if (tr.nodes[c].parent == node && tr.nodes[c].tok == R[j]) { found = (int)c; break; }
                    if (found < 0) break;
                    node = found; depth++;
                }
                rec[qi][k].acc.push_back(depth);
                rec[qi][k].size.push_back((int)tr.nodes.size());
                rec[qi][k].steps.push_back(tr.steps);
            }
        }
        if (clog)
            for (size_t i = 0; i < R.size(); i++) {
                // turn, token index, reply length, first sentence length, depth the chain follows, confidences
                fprintf(clog, "%zu\t%zu\t%zu\t%d\t%d", qi + 1, i, R.size(), fs, rec[qi][full7].acc[i]);
                for (float c : cf[i]) fprintf(clog, "\t%.4f", c);
                fprintf(clog, "\n");
            }
        fprintf(stderr, "turn %zu: %zu tokens, first sentence %d: %s\n", qi + 1, R.size(), fs, txt.substr(0, 60).c_str());
    }

    // verify cost of a forward with n rows (all with logits), at the conversation's end
    std::vector<double> vcost(kMaxOut + 1, 0);
    {
        const int base = pos;
        for (int n = 1; n <= kMaxOut; n++) {
            std::vector<int32_t> tt(n, 1000);
            double best = 1e9;
            for (int r = 0; r < 7; r++) {
                double t0 = now_ms();
                m.forward(tt.data(), n, base, n, out, vth);
                best = std::min(best, now_ms() - t0);
            }
            vcost[n] = best;
        }
        // one drafter step
        double t0 = now_ms();
        for (int r = 0; r < 50; r++) dr.step(1000, h.data(), base, h2.data());
        vcost[0] = (now_ms() - t0) / 50;
    }
    if (clog) {
        fprintf(clog, "#verify");
        for (int n = 0; n <= kMaxOut; n++) fprintf(clog, "\t%.2f", vcost[n]);
        fprintf(clog, "\n");
        fclose(clog);
    }
    printf("verify cost (ms) by rows on %d threads:", vth);
    for (int n = 1; n <= kMaxOut; n++) printf(" %d:%.1f", n, vcost[n]);
    printf("; one drafter step %.2f ms\n\n", vcost[0]);

    printf("%-20s %8s %8s %9s %12s %12s\n", "policy", "acc/fwd", "rows", "fwds(fs)", "fs ms", "all ms");
    for (int k = 0; k < np; k++) {
        double fs_ms = 0, all_ms = 0, acc_sum = 0, fw = 0, rows = 0; int fw_fs = 0;
        for (size_t qi = 0; qi < qs.size(); qi++) {
            const StepRec &s = rec[qi][k];
            const int n = (int)replies[qi].size();
            int i = 0;
            while (i < n) {
                const int a = std::min(s.acc[i], n - 1 - i);
                const double c = vcost[std::min(s.size[i], kMaxOut)] + s.steps[i] * vcost[0];
                if (i < first_sentence_len[qi]) { fs_ms += c; fw_fs++; }
                all_ms += c; acc_sum += a + 1; fw++; rows += s.size[i];
                i += a + 1;
            }
        }
        printf("%-20s %8.2f %8.2f %9d %12.0f %12.0f\n", pol[k].name.c_str(), acc_sum / fw, rows / fw, fw_fs, fs_ms, all_ms);
    }
    return 0;
}
