#!/usr/bin/env python3
"""Replay span drafts (prompt lookup) next to the MTP chain on question_probe logs (decision 0023).

usage: span_drafts.py PROBE_OUT[,PROBE_OUT...] [START_TSV,... [PREFIX_TSV,...]]

PROBE_OUT is research/experiments/question_probe.cpp's output: for every turn the cache before the
question (X), the question's tokens (Q), the greedy reply (F), the drafter's chain of 7 and its
confidences at every reply token (K), and the first 8 tokens of the replies speculated on the
turn's partial transcripts (R: the stale replies a turn can have).

At reply token i the engine verifies i and the chain of decision 0003 (drafts while the
confidence is at least 0.5, at most 3). A span draft is the continuation of the longest earlier
occurrence of the text's last L tokens (L >= MIN_MATCH) in a source: the conversation so far
with the question ("context"), the reply speculated on the turn's last partial that was not the
final ("stale": the stale drafts the final is verified with), both, or the replies to every
partial text of the turn ("staleall": 8 tokens each, an upper bound; "staleall5": 5 tokens each,
about what a speculation between two partials gets, the last as long as the bench's). Policies:
  mtp       the chain alone (today)
  tree      the chain and the span as two branches of one verify; rows = 1 + chain + the span's
            tokens not shared with the chain; accepts the longer agreeing branch
  replace   the span instead of the chain when the chain has no draft above 0.5 or the span's
            match is at least 3 tokens; else the chain
  oracle    the longer of the two at the chain's cost (the ceiling for any policy)
Every draft is verified by the target, so all of them give the same tokens (exact).
A forward with n rows costs verify[n] (3 threads, decision 0017) plus the drafter steps it ran.
The replay starts at the reply's first token (or at START_TSV's position: the pipeline bench's
turns, the tokens that were ready at the release) and runs 10 forwards or to the reply's end.
"""

import re
import sys

VERIFY = [2.12, 102.67, 111.80, 116.91, 135.81, 154.48, 171.74, 211.88, 223.25]
END_TURN = 106
GEN_PROMPT = [106, 107, 105, 4368, 107]


def load(path):
    turns = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        k = f[0]
        if k in ("X", "Q", "F", "K", "R"):
            t = int(f[1])
            d = turns.setdefault(t, {"chains": [], "stale": []})
        if k == "X":
            d["X"] = [int(x) for x in f[2].split(",")]
        elif k == "Q":
            d["Q"] = [int(x) for x in f[3].split(",")] if f[3] else []
        elif k == "F":
            d["R"] = [int(x) for x in f[3].split(",")] if f[3] else []
        elif k == "K":
            d["chains"].append(([int(x) for x in f[4].split(",")], [float(x) for x in f[5:12]]))
        elif k == "R":
            if f[4]:
                d["stale"].append([int(x) for x in f[4].split(",")])
                d.setdefault("stale_text", []).append(f[2])
    return turns


def chain_policy(chain, conf, k_max=3, p_min=0.5):
    k = steps = 0
    for d in range(k_max):
        steps += 1
        if conf[d] < p_min:
            break
        k += 1
        if chain[d] == END_TURN:
            break
    return chain[:k], steps


def lcp(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def span(seq, sources, min_match, max_len, max_match=8):
    """Continuation of the longest earlier occurrence of seq's suffix in any source."""
    for L in range(min(max_match, len(seq)), min_match - 1, -1):
        suf = seq[-L:]
        best = None
        for src, is_self in sources:
            hi = len(src) - L - (1 if is_self else 0)
            for j in range(hi, -1, -1):
                if src[j:j + L] == suf and j + L < len(src):
                    best = src[j + L:j + L + max_len]
                    break
            if best:
                return best, L
    return [], 0


def replay(turn, policy, source, min_match, max_len, start, n_fwd=10):
    X, Q, R, chains = turn["X"], turn["Q"], turn["R"], turn["chains"]
    prefix = X + Q + GEN_PROMPT
    i, ms, tok, fwd, extra_acc = start, 0.0, 0, 0, 0
    while i < len(R) and fwd < n_fwd:
        ch, steps = chain_policy(*chains[i])
        dm = lcp(ch, R[i + 1:])
        seq = prefix + R[:i + 1]
        srcs = []
        if source in ("context", "both"):
            srcs.append((seq, True))
        if source in ("stale", "both") and turn["stale"]:
            srcs.append((turn["stale"][-1], False))   # the last partial's reply: the stale drafts at the release
        if source == "staleall":
            srcs += [(s, False) for s in turn["stale"]]   # every partial's reply, 8 tokens (an upper bound)
        if source == "sched" and turn["stale"]:
            # the replies to the partials at the 500 ms marks (blocks 7, 14, 21, 28), 5 tokens each,
            # and the last one as long as the bench's stale drafts
            srcs += [(s[:5], False) for s in turn.get("sched", [])] + [(turn["stale"][-1], False)]
        if source == "staleall5" and turn["stale"]:
            # every partial's reply as far as a speculation between two partials gets (about 5
            # tokens), the last one as long as the bench's stale drafts
            srcs += [(s[:5], False) for s in turn["stale"][:-1]] + [(turn["stale"][-1], False)]
        sp, L = span(seq, srcs, min_match, max_len) if policy != "mtp" else ([], 0)
        ds = lcp(sp, R[i + 1:])
        if policy == "mtp" or not sp:
            rows, acc = 1 + len(ch), dm
        elif policy == "tree":
            rows, acc = 1 + len(ch) + len(sp) - lcp(sp, ch), max(dm, ds)
        elif policy == "replace":
            if not ch or L >= 3:
                rows, acc = 1 + len(sp), ds
            else:
                rows, acc = 1 + len(ch), dm
        elif policy == "oracle":
            rows, acc = 1 + len(ch), max(dm, ds)
        rows = min(rows, 8)
        acc = min(acc, len(R) - 1 - i)
        extra_acc += max(0, acc - dm)
        ms += VERIFY[rows] + steps * VERIFY[0]
        tok += acc + 1
        fwd += 1
        i += acc + 1
    return ms, tok, fwd, extra_acc


def main():
    turns = {}
    for n, p in enumerate(sys.argv[1].split(",")):
        for t, d in load(p).items():
            turns[(n, t)] = d
    starts, stale_len = {}, {}
    if len(sys.argv) > 2:
        # a pipeline bench TSV per probe log: the reply tokens ready at the release (speculation
        # hit), or the stale drafts accepted plus the bonus token (decoding starts after them)
        for n, p in enumerate(sys.argv[2].split(",")):
            lines = open(p).read().splitlines()
            h = lines[0].split("\t")
            for line in lines[1:]:
                r = dict(zip(h, line.split("\t")))
                if not r["turn"].isdigit():
                    continue
                spec = int(r["spec_tok"])
                acc, off = (int(x) for x in r["stale"].split("/"))
                starts[(n, int(r["turn"]))] = spec if spec > 0 else acc + 1
                # the stale reply's length: the drafts offered (at most 7 are), else the 8 logged
                stale_len[(n, int(r["turn"]))] = off if off < 7 else 8
    for key, n in stale_len.items():
        if key in turns and turns[key]["stale"]:
            turns[key]["stale"][-1] = turns[key]["stale"][-1][:n]
    if len(sys.argv) > 3:
        # the STT prefix transcripts per probe log (research/experiments/question_plan.py's input)
        for n, p in enumerate(sys.argv[3].split(",")):
            texts = {}
            for line in open(p):
                path, _, text = line.rstrip("\n").split("\t")
                m = re.search(r"q(\d\d)_k(\d\d)\.wav", path)
                if m and int(m.group(2)) in (7, 14, 21, 28):
                    texts.setdefault(int(m.group(1)) + 1, []).append(text)
            for t, tx in texts.items():
                d = turns.get((n, t))
                if d and d["stale"]:
                    esc = [x.replace("\t", "\\t") for x in tx]
                    d["sched"] = [r for r, st in zip(d["stale"], d["stale_text"]) if st in esc]
    print(f"{len(turns)} turns; start: {'the bench run' if starts else 'the first reply token'}")
    print(f"{'policy':<9} {'source':<8} {'min':>3} {'len':>3} {'tokens':>7} {'fwds':>5} {'tok/fwd':>7} "
          f"{'ms/tok':>7} {'extra':>6} {'ms to reply token 8':>19}")
    configs = [("mtp", "-", 0, 0)]
    for pol in ("tree", "replace", "oracle"):
        for src in ("context", "stale", "both", "staleall", "staleall5", "sched"):
            for mm in (1, 2, 3):
                for ml in (3, 5):
                    configs.append((pol, src, mm, ml))
    base8 = None
    per_turn = {}
    for pol, src, mm, ml in configs:
        ms = tok = fwd = extra = 0
        ms8 = 0.0
        for key, d in sorted(turns.items()):
            s = starts.get(key, 0)
            if s >= len(d["R"]):
                continue
            a, b, c, e = replay(d, pol, src, mm, ml, s)
            ms += a
            tok += b
            fwd += c
            extra += e
            # the time until the reply's first 8 tokens are known (the first audio waits for about
            # 4 words): 0 when the release had them ready
            need = min(8, len(d["R"])) - s
            if need <= 0:
                per_turn.setdefault((pol, src, mm, ml), []).append((key, 0.0))
                continue
            lo, hi = 1, 40
            while lo < hi:
                mid = (lo + hi) // 2
                if replay(d, pol, src, mm, ml, s, mid)[1] >= need:
                    hi = mid
                else:
                    lo = mid + 1
            t8 = replay(d, pol, src, mm, ml, s, lo)[0]
            ms8 += t8
            per_turn.setdefault((pol, src, mm, ml), []).append((key, t8))
        if base8 is None:
            base8 = ms8
        print(f"{pol:<9} {src:<8} {mm:>3} {ml:>3} {tok:>7} {fwd:>5} {tok / fwd:>7.3f} {ms / tok:>7.1f} {extra:>6} "
              f"{ms8:>10.0f} ({(ms8 - base8) / len(turns):+.1f}/turn)")
    for key in [("tree", "stale", 2, 3), ("replace", "stale", 1, 3), ("replace", "sched", 1, 3), ("tree", "context", 2, 3)]:
        b0, b1 = per_turn[("mtp", "-", 0, 0)], per_turn[key]
        # (log number from 0, turn): the turns whose 8th reply token comes sooner or later
        print(f"turns that change, {' '.join(str(x) for x in key)} against the chain (log:turn ms to reply token 8): " +
              " ".join(f"{k[0]}:{k[1]} {y - x:+.0f}" for (k, x), (_, y) in zip(b0, b1) if abs(y - x) >= 0.5))


if __name__ == "__main__":
    main()
