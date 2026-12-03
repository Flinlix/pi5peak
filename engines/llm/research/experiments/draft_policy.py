#!/usr/bin/env python3
"""Replay draft-length policies on tree_probe chain logs (decision 0017).

usage: draft_policy.py COST_LOG FIT_LOG[,FIT_LOG...] EVAL_LOG[,EVAL_LOG...]

A chain log (research/experiments/tree_probe.cpp, its 6th argument) has one line per reply token: the turn, the
token's index, the reply's length, its first sentence's length, how many of the drafter's chain
of 7 at that token follow the reply, and the drafter's confidences (its softmax over its
candidates) for the chain's drafts; and a line "#verify" with one drafter step's time and the
verify forward's time for 1..8 rows. Every chain policy verifies a prefix of that chain, so its
forwards can be replayed: from token i a forward that verifies k drafts accepts
min(depth, k) of them and costs verify(k + 1) plus the drafter steps it ran.

Policies:
- the confidence stop of decision 0003: draft while the confidence is at least p_min, at most
  k_max drafts (the step that falls below p_min is run and dropped);
- expected tokens per ms (the GPU stack's Inkling engine, its record 0030): after each drafter
  step d, keep it if the forward's expected tokens per ms rises with it, else stop; expected
  tokens 1 + sum_j prod_{i<=j} a(i, c_i), a() the acceptance of a draft at position i with
  confidence c given the drafts before it were accepted, measured on FIT_LOG (never on the
  logs it is scored on); time verify(d + 1) + d drafter steps.

The verify costs are COST_LOG's for every replay, so the logs differ only in their drafts.
"""

import sys

EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.01]
MAXPOS = 3  # positions 3..7 share a row of the table


def load(path):
    rows, cost = [], None
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if f[0] == "#verify":
            cost = [float(x) for x in f[1:]]
            continue
        turn, i, n, fs, depth = (int(x) for x in f[:5])
        rows.append((f"{path}:{turn}", i, n, fs, depth, [float(x) for x in f[5:]]))
    return rows, cost


def bucket(c):
    for b in range(len(EDGES) - 1):
        if c < EDGES[b + 1]:
            return b
    return len(EDGES) - 2


def fit(rows):
    hit = [[0] * (len(EDGES) - 1) for _ in range(MAXPOS + 1)]
    tot = [[0] * (len(EDGES) - 1) for _ in range(MAXPOS + 1)]
    for _, i, n, _, depth, cs in rows:
        for d, c in enumerate(cs, 1):
            if i + d >= n:  # no reply token to compare with
                break
            if depth < d - 1:  # an earlier draft failed: this one is never verified alone
                break
            p, b = min(d, MAXPOS), bucket(c)
            tot[p][b] += 1
            hit[p][b] += depth >= d
    table = [[(hit[p][b] + 0.5) / (tot[p][b] + 1.0) for b in range(len(EDGES) - 1)] for p in range(MAXPOS + 1)]
    return table, tot


def policy_conf(p_min, k_max):
    def choose(cs, cost, table):
        k = steps = 0
        for c in cs[:k_max]:
            steps += 1
            if c < p_min:
                break
            k += 1
        return k, steps

    return choose


def policy_ev(k_max, weight=1.0):
    def choose(cs, cost, table):
        e, prod, k, steps = 1.0, 1.0, 0, 0
        for d, c in enumerate(cs[:k_max], 1):
            steps += 1
            a = table[min(d, MAXPOS)][bucket(c)] * weight
            e2 = e + prod * a
            if e2 / (cost[d + 1] + steps * cost[0]) <= e / (cost[d] + steps * cost[0]):
                break
            e, prod, k = e2, prod * a, d
        return k, steps

    return choose


def replay(rows, cost, table, choose):
    by_turn = {}
    for r in rows:
        by_turn.setdefault(r[0], []).append(r)
    fs_ms = all_ms = toks = fwds = drafted = 0.0
    for turn in by_turn.values():
        turn.sort(key=lambda r: r[1])
        n, fs = turn[0][2], turn[0][3]
        i = 0
        while i < n:
            _, _, _, _, depth, cs = turn[i]
            k, steps = choose(cs, cost, table)
            a = min(depth, k, n - 1 - i)
            c = cost[k + 1] + steps * cost[0]
            if i < fs:
                fs_ms += c
            all_ms += c
            toks += a + 1
            fwds += 1
            drafted += k
            i += a + 1
    return fs_ms, all_ms, toks / fwds, drafted / fwds


def main():
    rows_c, cost = load(sys.argv[1])
    fit_rows = [r for p in sys.argv[2].split(",") for r in load(p)[0]]
    ev_rows = [r for p in sys.argv[3].split(",") for r in load(p)[0]]
    table, tot = fit(fit_rows)
    print("verify ms by rows:", " ".join(f"{x:.1f}" for x in cost[1:]), f"; drafter step {cost[0]:.2f} ms")
    print("acceptance by position and confidence (fitted on", sys.argv[2], ")")
    print("pos  " + " ".join(f"<{EDGES[b + 1]:.2f}".rjust(12) for b in range(len(EDGES) - 1)))
    for p in range(1, MAXPOS + 1):
        print(f"{p}{'+' if p == MAXPOS else ' '}   " + " ".join(f"{table[p][b]:.2f} ({tot[p][b]:4d})".rjust(12) for b in range(len(EDGES) - 1)))
    pols = [("conf 0.5, at most 3 (0003, in use)", policy_conf(0.5, 3))]
    for pm, km in ((0.4, 3), (0.6, 3), (0.5, 4), (0.5, 2)):
        pols.append((f"conf {pm}, at most {km}", policy_conf(pm, km)))
    for km in (3, 4, 5, 7):
        pols.append((f"expected tokens per ms, at most {km}", policy_ev(km)))
    for w in (0.8, 1.2):
        pols.append((f"expected tokens per ms, at most 5, a x {w}", policy_ev(5, w)))
    print(f"\n{'policy':45s} {'first sentences':>16s} {'replies':>10s} {'tok/fwd':>8s} {'drafts/fwd':>10s}")
    base = None
    for name, ch in pols:
        fs_ms, all_ms, tpf, dpf = replay(ev_rows, cost, table, ch)
        if base is None:
            base = (fs_ms, all_ms)
        print(f"{name:45s} {fs_ms / 1000:9.2f} s {100 * (fs_ms / base[0] - 1):+5.1f}% {all_ms / 1000:7.2f} s {100 * (all_ms / base[1] - 1):+5.1f}% {tpf:8.2f} {dpf:10.2f}")


if __name__ == "__main__":
    main()
