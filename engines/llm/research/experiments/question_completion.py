#!/usr/bin/env python3
"""Replay "predict the end of the question" on the pipeline bench's partials (decision 0022).

usage: question_completion.py PREFIX_TSV PROBE_OUT[,PROBE_OUT_B] BENCH_TSV[,BENCH_TSV...]

PREFIX_TSV: `engines/stt/build/pk transcribe` of every 80 ms prefix of the bench questions (the
partials the pipeline can make) and of the whole files (the finals), with each encode's ms.
PROBE_OUT: research/experiments/question_probe.cpp's output for the plans of question_plan.py: the
greedy completion of every partial text in three forms (C, with the drafter's chain at each
completion token, CK), the first 8 tokens of the reply to every partial and predicted text (R),
the final's tokens (Q) and reply (F), the forward costs (#prefill).
BENCH_TSV: pipeline bench runs of the same questions (per turn: partials, tokens ready at the
release, stale drafts accepted, time to first audio), to check the replayed timeline.

Part 1 (text only): for each turn, does the completion of a partial equal the final exactly?
Part 2 (timeline): the pipeline's listening loop replayed on the bench's 80 ms blocks: a partial
when 500 ms of new audio are in (its encode's ms), the partial's prefill (`user_partial`, the
question's tokens but the last, 15 layers), the speculation's first pass (`gen_start`, with the
stale drafts as rows), then MTP decode steps until the next partial is due or the release; a new
partial text drops the speculation (its tokens become the stale drafts). With a completion rule
the speculation answers the predicted question instead; the completion costs its forwards (the
drafter's chain verified, as in decode) before it. At the release: a hit if the speculation
answered the final exactly (n tokens ready), else a miss (the stale drafts the final accepts).
The time to first audio after the final transcript is estimated from the bench runs' turns with
the same n (hit) or the same accepted stale drafts (miss), so a rule's gain is the difference of
those estimates over the turns.
"""

import re
import statistics
import sys

VERIFY = [2.12, 102.67, 111.80, 116.91, 135.81, 154.48, 171.74, 211.88, 223.25]
END_TURN = 106
GEN_PROMPT = [106, 107, 105, 4368, 107]
PUNCT = ".?!,;:… "
BLOCK_MS = 80.0
SPEC_TOKENS = 48
PASS_6 = 108.7   # the probe's forward of 6 tokens with logits, 4 threads (#prefill)


def unesc(s):
    return s.replace("\\t", "\t").replace("\\n", "\n").replace("\\\\", "\\")


def ints(s):
    return [int(x) for x in s.split(",")] if s else []


def load_prefixes(path):
    d = {}
    for line in open(path):
        p, ms, t = line.rstrip("\n").split("\t")
        m = re.search(r"q(\d\d)(?:_k(\d\d))?\.wav", p)
        q, k = int(m.group(1)) + 1, int(m.group(2)) if m.group(2) else None
        d.setdefault(q, {"k": {}, "final": None})
        if k is None:
            d[q]["final"] = t
        else:
            d[q]["k"][k] = (t, float(ms))
    for q in d:
        d[q]["blocks"] = max(d[q]["k"]) + 1
    return d


def load_probe(paths):
    pf0, pf1, turns = {}, {}, {}
    for idx, path in enumerate(paths):
        last_c = None
        for line in open(path):
            f = line.rstrip("\n").split("\t")
            if idx > 0 and f[0] not in ("C", "CK", "R"):
                continue   # a later log (stage b) repeats the conversation: only its new items count
            if f[0] == "#prefill":
                pf0[int(f[1])], pf1[int(f[1])] = float(f[2]), float(f[3])
                continue
            t = int(f[1])
            d = turns.setdefault(t, {"C": {}, "R": {}, "toks": {}})
            if f[0] == "C":
                text = unesc(f[2])
                last_c = {"comp": unesc(f[3]), "ids": ints(f[4]), "end": int(f[5]), "top3": f[6], "chains": []}
                d["C"][text] = last_c
                d["toks"][text] = ints(f[8])
            elif f[0] == "CK":
                last_c["chains"].append((ints(f[4]), [float(x) for x in f[5:12]]))
            elif f[0] == "R":
                d["R"][unesc(f[2])] = ints(f[4])
                d["toks"][unesc(f[2])] = ints(f[5])
            elif f[0] == "Q":
                d["final"] = unesc(f[2])
                d["toks"][d["final"]] = ints(f[3])
            elif f[0] == "F":
                d["reply"] = ints(f[3])
                d["R"][d["final"]] = d["reply"]
            elif f[0] == "K":
                d.setdefault("chains", []).append((ints(f[4]), [float(x) for x in f[5:12]]))
    return pf0, pf1, {t: d for t, d in turns.items() if "reply" in d}   # a cut log: its complete turns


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


def drafted_forwards(seq, chains):
    """Forwards (and their ms) to decode seq[0..] with the chain, until the token after seq is known.

    seq[i] is known before its forward (seq[0] from the pass before); chains[i] is the drafter's
    chain at seq[i]; the last element of seq is the token that ends the run (here the end of the
    user turn), known once the forward before it is done."""
    i, fw, ms = 0, [], 0.0
    m = len(seq) - 1
    while i < m:
        ch, steps = chain_policy(*chains[i])
        a = min(lcp(ch, seq[i + 1:]), m - 1 - i)
        cost = VERIFY[1 + len(ch)] + steps * VERIFY[0]
        fw.append(cost)
        ms += cost
        i += a + 1
    return fw


def forms(p):
    out = {"asis": p}
    s = p.rstrip(PUNCT)
    if s and s != p:
        out["nopunct"] = s
    w = s.split(" ")
    if len(w) >= 2:
        out["dropword"] = " ".join(w[:-1]).rstrip(PUNCT)
    return out


def predict(turn, p, rule):
    """The text a rule speculates on for partial p, and the completion's forwards (ms each).

    "form:N" completes the form with at most N tokens; a completion that has not ended by then is
    given up (its forwards are paid) and the partial itself is speculated on, as without a rule."""
    cap = 12
    if ":" in rule:
        rule, n = rule.split(":")
        cap = int(n)
    if rule == "none":
        return p, [], 0.0
    if rule == "perfect":   # the ceiling: a predictor that always knows the final, for free
        return turn["final"], [], 0.0
    if rule == "oracle":    # the best of the three forms, when one completes into the final, for free
        for b in forms(p).values():
            c = turn["C"].get(b)
            if c is not None and (b + c["comp"]).strip() == turn["final"]:
                return turn["final"], [], 0.0
        return p, [], 0.0
    if rule == "paid":      # the partial itself, after paying for the completion of its "dropword" form
        q, fw, extra = predict(turn, p, "dropword")
        return p, fw, extra
    if rule == "qmark":
        # no model: a partial without closing punctuation is speculated on with "?" appended
        # (the same first pass, one token longer)
        if p.rstrip()[-1:] in ".?!":
            return p, [], 0.0
        return p.rstrip() + "?", [], 0.0
    if rule == "punct":
        # close a partial without closing punctuation with the mark Gemma puts first (". ? !"),
        # written as the speech recognizer writes it (no space before it, also in French)
        if p.rstrip()[-1:] in ".?!":
            return p, [], 0.0
        c = turn["C"].get(p)
        first = c["comp"].lstrip()[:1] if c is not None else ""
        # the mark is read from one more logits row (the partial's last token) in the first pass;
        # when it closes the partial, that pass's generation prompt was for the partial without
        # it, and the mark and the prompt take one more pass (about 110 ms: 6 tokens with logits)
        if first and first in ".?!":
            return p.rstrip() + first, [], VERIFY[2] - VERIFY[1] + PASS_6
        return p, [], VERIFY[2] - VERIFY[1]
    if rule == "unpunct":   # complete only a partial without closing punctuation
        if p.rstrip()[-1:] in ".?!":
            return p, [], 0.0
        base = p
    else:
        base = forms(p).get(rule)
        if base is None:
            return p, [], 0.0
    c = turn["C"].get(base)
    if c is None:
        return p, [], 0.0
    if not c["ids"]:
        # the end of the user turn is the first token: one more logits row in the first pass
        return base, [], VERIFY[2] - VERIFY[1]
    if len(c["ids"]) > cap or c["end"] != END_TURN:
        # no end within the cap: the partial is speculated on after the forwards spent
        n = min(cap, len(c["ids"]) - 1)
        return p, drafted_forwards(c["ids"][:n + 1], c["chains"]), 0.0
    fw = drafted_forwards(c["ids"] + [c["end"]], c["chains"])
    return (base + c["comp"]).strip(), fw, 0.0


class Spec:
    def __init__(self):
        self.text, self.active, self.n, self.reply = None, False, 0.0, []
        self.stale = []
        self.cache = []


def simulate(turn, pre, pf0, pf1, rule, step_ms, tok_per_step, log=None, scale=1.0):
    """The listening loop of pipeline/src/pipeline_reply.cpp (listen_step, speculate) on one turn.

    scale multiplies every compute time (encode, prefill, forwards), to fit the runs' timing."""
    nb = pre["blocks"]
    t_rel = nb * BLOCK_MS
    t, k_last, last_text, partials = 0.0, 0, None, 0
    s = Spec()
    final = turn["final"]

    def reply_of(text):
        # a partial with a closing mark appended (rule qmark) that the probe did not answer:
        # taken as answered like the partial (its stale drafts the same)
        if text not in turn["R"] and text[:-1] in turn["R"]:
            return turn["R"][text[:-1]]
        return turn["R"].get(text, [])

    def toks(text):
        if text not in turn["toks"] and text[:-1] in turn["toks"]:
            return turn["toks"][text[:-1]] + [-1]   # one token more
        return turn["toks"].get(text)

    def prefill(n, logits):
        if n <= 0:
            return 0.0
        tab = pf1 if logits else pf0
        return scale * tab.get(n, tab[max(tab)] * n / max(tab))

    def speculate(text, stop_block):
        nonlocal t
        if s.active and s.text == text:
            pass
        else:
            stale = s.reply[:int(s.n)] if (s.active and int(s.n) > 0) else s.stale
            s.stale = []
            s.active = False
            u = toks(text)
            if u is None:
                return
            # user_partial: the text's tokens but the last, after what the cache shares
            up = u[:-1]
            c = lcp(s.cache, up)
            t += prefill(len(up) - c, False)
            s.cache = up
            if t >= t_rel:
                return
            # gen_start: the rest, the generation prompt, the stale drafts as rows
            full = u + GEN_PROMPT
            c = min(lcp(s.cache, full), len(full) - 1)
            nd = min(len(stale), 7)
            t += prefill(len(full) - c, True) + scale * (VERIFY[1 + nd] - VERIFY[1] if nd else 0)
            if t >= t_rel:
                return   # cancelled by the release: its stale drafts are lost with it
            s.cache = full
            s.text, s.active, s.reply = text, True, reply_of(text)
            a = lcp(stale[:nd], s.reply) if nd else 0
            s.n = float(a)
        while s.n < SPEC_TOKENS:
            if t >= t_rel or min(nb, int(t // BLOCK_MS)) >= stop_block:
                return
            t += scale * step_ms
            if t > t_rel:
                return   # the release came during this step; its tokens are not ready
            s.n += tok_per_step

    while True:
        a = min(nb, int(t // BLOCK_MS))
        if t >= t_rel:
            break
        if a >= k_last + 7 and a < nb:
            k = a
            text, enc = pre["k"][k]
            enc *= scale
            if t + enc >= t_rel:
                break   # the release cancels a running partial
            t += enc
            partials += 1
            k_last = k
            if text and text != last_text:
                last_text = text
                q, fw, extra = predict(turn, text, rule)
                stop_block = k_last + 7
                stopped = False
                for ms in fw:
                    if min(nb, int(t // BLOCK_MS)) >= stop_block or t >= t_rel:
                        stopped = True
                        break
                    t += scale * ms
                t += scale * extra
                if log is not None:
                    log.append((k, text, q, len(fw), round(t)))
                if not stopped and q is not None and t < t_rel:
                    speculate(q, stop_block)
        else:
            t = (a + 1) * BLOCK_MS
    if s.active and s.text == final:
        return {"hit": True, "n": int(s.n), "acc": 0, "partials": partials, "text": s.text}
    stale = s.reply[:int(s.n)] if (s.active and int(s.n) > 0) else s.stale
    acc = lcp(stale[:7], turn["reply"])
    return {"hit": False, "n": 0, "acc": acc, "partials": partials, "text": s.text, "offered": min(len(stale), 7)}


def load_bench(paths):
    runs = []
    for p in paths:
        lines = open(p).read().splitlines()
        h = lines[0].split("\t")
        run = {}
        for line in lines[1:]:
            r = dict(zip(h, line.split("\t")))
            if not r["turn"].isdigit():
                continue
            acc, off = (int(x) for x in r["stale"].split("/"))
            run[int(r["turn"])] = {"partials": int(r["partials"]), "spec": int(r["spec_tok"]), "acc": acc, "off": off,
                                   "after_stt": float(r["TTFA_ms"]) - float(r["stt_ms"]), "ttfa": float(r["TTFA_ms"])}
        runs.append(run)
    return runs


def cost_model(runs):
    """Mean time to first audio after the final transcript, by tokens ready (hit) or stale accepted (miss)."""
    hit, miss = {}, {}
    for run in runs:
        for r in run.values():
            if r["spec"] > 0:
                hit.setdefault(min(r["spec"], 6), []).append(r["after_stt"])
            else:
                miss.setdefault(min(r["acc"], 2), []).append(r["after_stt"])
    h = {k: statistics.mean(v) for k, v in hit.items()}
    m = {k: statistics.mean(v) for k, v in miss.items()}
    return h, m


def estimate(res, h, m):
    if res["hit"]:
        n = min(max(res["n"], 1), 6)
        while n not in h:
            n += 1
        return h[n]
    return m[min(res["acc"], 2) if min(res["acc"], 2) in m else 0]


def main():
    pre = load_prefixes(sys.argv[1])
    pf0, pf1, turns = load_probe(sys.argv[2].split(","))
    runs = load_bench(sys.argv[3].split(","))

    # decode speed of a speculation: the chain replayed on the replies' first 16 tokens
    fws, toks = [], 0
    for d in turns.values():
        R = d["reply"][:16]
        i = 0
        while i < len(R):
            ch, steps = chain_policy(*d["chains"][i])
            a = min(lcp(ch, R[i + 1:]), len(R) - 1 - i)
            fws.append(VERIFY[1 + len(ch)] + steps * VERIFY[0])
            toks += a + 1
            i += a + 1
    step_ms, tps = statistics.mean(fws), toks / len(fws)
    print(f"speculation decode: {step_ms:.1f} ms a forward, {tps:.2f} tokens a forward ({step_ms / tps:.1f} ms a token)")
    print(f"prefill (4 threads): 15 layers 1/8/16 tokens {pf0[1]:.0f}/{pf0[8]:.0f}/{pf0[16]:.0f} ms, "
          f"with logits {pf1[1]:.0f}/{pf1[8]:.0f}/{pf1[16]:.0f} ms")

    # part 1: text only
    print("\n== Part 1: does a partial's completion equal the final? (every partial text of the turn)")
    rules = ["asis", "nopunct", "dropword", "punct", "qmark"]
    tot = {r: [0, 0, 0] for r in rules}
    examples = []
    for q in sorted(turns):
        d = turns[q]
        final = d["final"]
        texts = []
        for k in sorted(pre[q]["k"]):
            tx = pre[q]["k"][k][0]
            if k >= 7 and tx and tx not in texts:
                texts.append(tx)
        for p in texts:
            for r in rules:
                qtext = predict(d, p, r)[0]
                tot[r][0] += 1
                if p == final:
                    tot[r][2] += qtext != final   # a partial that was the final, completed into another text
                elif qtext == final:
                    tot[r][1] += 1
                    examples.append((q, r, p, qtext))
    for r in rules:
        n, good, bad = tot[r]
        print(f"  {r:<9} {n:4d} partial texts: completion == final where the partial was not: {good}; "
              f"a partial that was the final completed into another text: {bad}")
    for q, r, p, qt in examples:
        print(f"    turn {q:2d} {r:<9} {p!r} -> {qt!r}")

    # completion lengths
    lens = [len(c["ids"]) for d in turns.values() for c in d["C"].values()]
    fwn = [len(drafted_forwards(c["ids"] + [c["end"]], c["chains"])) for d in turns.values() for c in d["C"].values() if c["ids"]]
    ends = sum(1 for d in turns.values() for c in d["C"].values() if c["end"] != END_TURN and c["ids"])
    print(f"  completion tokens: mean {statistics.mean(lens):.2f}, median {statistics.median(lens)}, "
          f"0 tokens (the turn ends at once) {sum(1 for x in lens if x == 0)}/{len(lens)}, "
          f"no end within 12 tokens {ends}; forwards with the chain when not empty: mean {statistics.mean(fwn):.2f}")

    # part 2: timeline
    h, m = cost_model(runs)
    print("\n== Part 2: the timeline replayed")
    print("  after-STT cost model (bench runs): hit by tokens ready " +
          ", ".join(f"{k}:{v:.0f}" for k, v in sorted(h.items())) +
          "; miss by stale accepted " + ", ".join(f"{k}{'+' if k == 2 else ''}:{v:.0f}" for k, v in sorted(m.items())))
    nobs = sum(len([1 for run in runs if q in run]) for q in turns)

    def agreement(scale):
        base = {q: simulate(turns[q], pre[q], pf0, pf1, "none", step_ms, tps, scale=scale) for q in turns}
        hit = sum((run[q]["spec"] > 0) == base[q]["hit"] for q in turns for run in runs if q in run)
        part = sum(run[q]["partials"] == base[q]["partials"] for q in turns for run in runs if q in run)
        return base, hit, part

    print("  compute scale: the replay's hit or miss and partial count against the runs' turns")
    fits = []
    for scale in (0.6, 0.7, 0.8, 0.9, 1.0):
        _, hit, part = agreement(scale)
        fits.append((hit + part, scale))
        print(f"    {scale:.1f}: hit or miss {hit}/{nobs}, partials {part}/{nobs}")
    best = max(fits)[1]
    base, _, _ = agreement(best)
    print(f"  turn  replay at scale {best:.1f}: partials hit n acc | bench runs: partials, tokens ready, stale accepted/offered")
    for q in sorted(turns):
        b = base[q]
        obs = [run[q] for run in runs if q in run]
        print(f"  {q:4d}  {b['partials']} {'hit ' if b['hit'] else 'miss'} {b['n']:2d} {b['acc']}   | " +
              "  ".join(f"{o['partials']},{o['spec']},{o['acc']}/{o['off']}" for o in obs))

    for scale in sorted({best, 0.8, 1.0}):
        base, _, _ = agreement(scale)
        print(f"\n  scale {scale:.1f}: replayed mean of the estimate without completion "
              f"{statistics.mean(estimate(base[q], h, m) for q in turns):.0f} ms after the final transcript")
        for rule in ["asis", "unpunct", "nopunct", "dropword", "nopunct:4", "dropword:4", "dropword:2", "two", "punct", "qmark", "oracle", "perfect"]:
            gain, up, down, better, worse, fwn = [], [], [], 0, 0, []
            for q in sorted(turns):
                log = []
                if rule == "two":
                    # the partial and its predicted question speculated side by side (two branches
                    # in each forward, about 20 % more per forward): the better of the two outcomes
                    va = simulate(turns[q], pre[q], pf0, pf1, "dropword", 1.2 * step_ms, tps, log, scale=scale)
                    vb = simulate(turns[q], pre[q], pf0, pf1, "paid", 1.2 * step_ms, tps, None, scale=scale)
                    v = va if estimate(va, h, m) <= estimate(vb, h, m) else vb
                else:
                    v = simulate(turns[q], pre[q], pf0, pf1, rule, step_ms, tps, log, scale=scale)
                b = base[q]
                fwn += [x[3] for x in log]
                gain.append(estimate(b, h, m) - estimate(v, h, m))
                if v["hit"] and not b["hit"]:
                    up.append(q)
                if b["hit"] and not v["hit"]:
                    down.append(q)
                if not v["hit"] and not b["hit"]:
                    better += v["acc"] > b["acc"]
                    worse += v["acc"] < b["acc"]
            print(f"  {rule:<10} miss->hit {up}, hit->miss {down}; misses with more stale accepted {better}, fewer {worse}; "
                  f"completion forwards per partial {statistics.mean(fwn) if fwn else 0:.2f}; "
                  f"gain on the mean {statistics.mean(gain):+.0f} ms (per turn {' '.join(f'{x:+.0f}' for x in gain)})")
    print("\n  bench means (time to first audio): " + ", ".join(f"{statistics.mean(r['ttfa'] for r in run.values()):.0f}" for run in runs))


if __name__ == "__main__":
    main()
