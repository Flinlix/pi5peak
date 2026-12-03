// Probe for two "works only sometimes" ideas (decisions 0022, 0023), offline, greedy, exact.
// Runs a conversation one token at a time as the session would keep it (the system turn, each
// final question, its greedy reply, the close and the next user turn). At each turn, before the
// reply, it evaluates texts from a plan file in the turn's own context:
//   C <text>    complete the user text: decode it as the open user turn, then greedily up to 12
//               tokens until the end of the user turn; prints the completion and the MTP
//               drafter's chain at each completion token (the forwards a drafted completion takes)
//   R <text> N  the first N tokens of the greedy reply to <text> (a speculation's tokens)
// Then it decodes the final question's reply and prints, at every reply token, the drafter's
// chain of 7 and its confidences (for a replay of extra drafts next to the chain) and the
// cache before the reply (the context a span can be copied from).
//
// usage: question_probe model.g4w system.txt plan.tsv [max_reply] > out.tsv
// plan.tsv: one line per item, "T\t<final text>" starts a turn, then its "C"/"R" lines.
// build (after `make build/libg4.a`): see results/2026-11-28-question-completion/README.md
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "g4/model.h"
#include "../../src/mtp.h"
#include "../../src/threadpool.h"
#include "../../src/tokenizer.h"
#include "../../src/weightfile.h"
using namespace g4;

constexpr int32_t BOS = 2, TURN = 105, END_TURN = 106, NL = 107, USER = 2364, MODEL = 4368, SYSTEM = 9731, EOS = 1;
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::string esc(const std::string &s) {
    std::string o;
    for (char c : s) {
        if (c == '\t') o += "\\t";
        else if (c == '\n') o += "\\n";
        else if (c == '\\') o += "\\\\";
        else o += c;
    }
    return o;
}
static std::string ids(const std::vector<int32_t> &v) {
    std::string o;
    for (size_t i = 0; i < v.size(); i++) { if (i) o += ','; o += std::to_string(v[i]); }
    return o;
}
static std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\n"), b = s.find_last_not_of(" \t\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

struct Item { char kind; std::string text; int n; };
struct Turn { std::string final_text; std::vector<Item> items; };

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: question_probe model.g4w system.txt plan.tsv [max_reply]\n"); return 2; }
    const int max_reply = argc > 4 ? atoi(argv[4]) : 256;
    ThreadPool pool(4);
    ModelOptions mo;
    Model m(argv[1], pool, mo);
    const WeightFile *wf = m.weight_file();
    if (!wf) { fprintf(stderr, "needs a .g4w\n"); return 2; }
    Tokenizer tok(*wf);
    Drafter dr(*wf, m);
    dr.set_threads(&pool, 3);
    std::string sys;
    { std::ifstream f(argv[2]); std::stringstream s; s << f.rdbuf(); sys = trim(s.str()); }
    std::vector<Turn> turns;
    {
        std::ifstream f(argv[3]);
        std::string l;
        while (std::getline(f, l)) {
            if (l.empty()) continue;
            const char k = l[0];
            std::string rest = l.size() > 2 ? l.substr(2) : "";
            if (k == 'T') { turns.push_back({trim(rest), {}}); continue; }
            if (turns.empty()) { fprintf(stderr, "plan: an item before the first turn\n"); return 2; }
            int n = 0;
            if (k == 'R') { size_t t = rest.rfind('\t'); n = atoi(rest.substr(t + 1).c_str()); rest = rest.substr(0, t); }
            turns.back().items.push_back({k, trim(rest), n});
        }
    }

    std::vector<int32_t> cache = {BOS, TURN, SYSTEM, NL};
    { auto s = tok.encode_text(sys); cache.insert(cache.end(), s.begin(), s.end()); }
    cache.insert(cache.end(), {END_TURN, NL, TURN, USER, NL});
    Candidates out[kMaxOut];
    m.forward(cache.data(), (int)cache.size(), 0, 0, out, 4);
    std::vector<float> h(kEmbd), hh(kEmbd), h2(kEmbd);
    const std::vector<int32_t> gen_prompt = {END_TURN, NL, TURN, MODEL, NL};
    auto stop_tok = [](int32_t t) { return t == END_TURN || t == EOS || t == TURN; };

    // the drafter's chain of 7 at token t (position pos, not yet in the KV), h = the row that predicted t
    auto chain = [&](int32_t t, int pos, std::vector<int32_t> &ct, std::vector<float> &cf) {
        ct.clear(); cf.clear();
        hh = h;
        int32_t last = t;
        for (int d = 0; d < 7; d++) {
            float conf = 1.f;
            int32_t x = dr.step(last, hh.data(), pos, h2.data(), &conf);
            ct.push_back(x); cf.push_back(conf);
            hh.swap(h2);
            last = x;
        }
    };
    auto print_chain = [&](const char *tag, size_t ti, int i, int32_t t, const std::vector<int32_t> &ct, const std::vector<float> &cf) {
        printf("%s\t%zu\t%d\t%d\t%s", tag, ti + 1, i, t, ids(ct).c_str());
        for (float c : cf) printf("\t%.4f", c);
        printf("\n");
    };

    // costs of the forwards the pipeline's timeline is made of (at the conversation's start)
    {
        const int base = (int)cache.size();
        for (int n = 1; n <= 24; n++) {
            std::vector<int32_t> tt(n, 1000);
            double b0 = 1e9, b1 = 1e9;
            for (int r = 0; r < 3; r++) {
                double t0 = now_ms(); m.forward(tt.data(), n, base, 0, out, 4); b0 = std::min(b0, now_ms() - t0);
                t0 = now_ms(); m.forward(tt.data(), n, base, 1, out, 4); b1 = std::min(b1, now_ms() - t0);
            }
            printf("#prefill\t%d\t%.1f\t%.1f\n", n, b0, b1);
        }
        fflush(stdout);
    }

    for (size_t ti = 0; ti < turns.size(); ti++) {
        const int ustart = (int)cache.size();
        printf("X\t%zu\t%s\n", ti + 1, ids(cache).c_str());
        for (const Item &it : turns[ti].items) {
            const double t0 = now_ms();
            std::vector<int32_t> u = tok.encode_text(it.text);
            if (it.kind == 'C') {
                if (u.empty()) continue;
                m.forward(u.data(), (int)u.size(), ustart, 1, out, 4);
                int pos = ustart + (int)u.size();
                int32_t t = out[0].top[0].second;
                memcpy(h.data(), m.hidden(0), kEmbd * sizeof(float));
                // the first token's top 3 (how sure the model is that the user turn ends here)
                std::string top3;
                for (int j = 0; j < 3 && j < (int)out[0].top.size(); j++) {
                    char b[64]; snprintf(b, sizeof b, "%s%d:%.2f", j ? "," : "", out[0].top[j].second, out[0].top[j].first); top3 += b;
                }
                std::vector<int32_t> comp;
                std::vector<std::vector<int32_t>> cts;
                std::vector<std::vector<float>> cfs;
                std::vector<int32_t> ct; std::vector<float> cf;
                while ((int)comp.size() < 12 && !stop_tok(t) && t != NL) {
                    chain(t, pos, ct, cf); cts.push_back(ct); cfs.push_back(cf);
                    comp.push_back(t);
                    m.forward(&t, 1, pos, 1, out, 4);
                    pos++;
                    t = out[0].top[0].second;
                    memcpy(h.data(), m.hidden(0), kEmbd * sizeof(float));
                }
                std::string ctext;
                for (int32_t x : comp) ctext += tok.piece(x);
                // kind, turn, text, completion, its tokens, the token that ended it, top 3 of the first, ms, the text's tokens
                printf("C\t%zu\t%s\t%s\t%s\t%d\t%s\t%.0f\t%s\n", ti + 1, esc(it.text).c_str(), esc(ctext).c_str(), ids(comp).c_str(), t, top3.c_str(), now_ms() - t0, ids(u).c_str());
                for (size_t i = 0; i < comp.size(); i++) print_chain("CK", ti, (int)i, comp[i], cts[i], cfs[i]);
            } else if (it.kind == 'R') {
                std::vector<int32_t> p = u;
                p.insert(p.end(), gen_prompt.begin(), gen_prompt.end());
                m.forward(p.data(), (int)p.size(), ustart, 1, out, 4);
                int pos = ustart + (int)p.size();
                int32_t t = out[0].top[0].second;
                std::vector<int32_t> r;
                while ((int)r.size() < it.n && !stop_tok(t)) {
                    r.push_back(t);
                    if ((int)r.size() == it.n) break;
                    m.forward(&t, 1, pos, 1, out, 4);
                    pos++;
                    t = out[0].top[0].second;
                }
                std::string rt;
                for (int32_t x : r) rt += tok.piece(x);
                printf("R\t%zu\t%s\t%s\t%s\t%s\n", ti + 1, esc(it.text).c_str(), esc(rt).c_str(), ids(r).c_str(), ids(u).c_str());
            }
            fflush(stdout);
        }
        // the final question and its reply, with the drafter's chain at every reply token
        std::vector<int32_t> p = tok.encode_text(turns[ti].final_text);
        printf("Q\t%zu\t%s\t%s\n", ti + 1, esc(turns[ti].final_text).c_str(), ids(p).c_str());
        p.insert(p.end(), gen_prompt.begin(), gen_prompt.end());
        m.forward(p.data(), (int)p.size(), ustart, 1, out, 4);
        cache.insert(cache.end(), p.begin(), p.end());
        int pos = (int)cache.size();
        int32_t t = out[0].top[0].second;
        memcpy(h.data(), m.hidden(0), kEmbd * sizeof(float));
        std::vector<int32_t> R;
        std::vector<int32_t> ct; std::vector<float> cf;
        while ((int)R.size() < max_reply && !stop_tok(t)) {
            chain(t, pos, ct, cf);
            print_chain("K", ti, (int)R.size(), t, ct, cf);
            R.push_back(t);
            m.forward(&t, 1, pos, 1, out, 4);
            pos++;
            t = out[0].top[0].second;
            memcpy(h.data(), m.hidden(0), kEmbd * sizeof(float));
        }
        std::string rt;
        for (int32_t x : R) rt += tok.piece(x);
        printf("F\t%zu\t%s\t%s\n", ti + 1, esc(rt).c_str(), ids(R).c_str());
        cache.insert(cache.end(), R.begin(), R.end());
        const std::vector<int32_t> close = {END_TURN, NL, TURN, USER, NL};
        m.forward(close.data(), (int)close.size(), (int)cache.size(), 0, out, 4);
        cache.insert(cache.end(), close.begin(), close.end());
        fprintf(stderr, "turn %zu: %zu reply tokens\n", ti + 1, R.size());
        fflush(stdout);
    }
    return 0;
}
