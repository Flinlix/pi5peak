#!/usr/bin/env python3
"""The last partial before the release, its completion and its stale drafts (decision 0022).

usage: last_partial.py PREFIX_TSV PROBE_OUT_A,PROBE_OUT_B
       last_partial.py --stt PREFIX_TSV[,PREFIX_TSV...]   (the transcripts only, no model)

For every turn, the partials at the 500 ms marks as the bench feeds the audio (blocks 7, 14, 21,
...; and one block later each, as the pipeline often makes them): the last one before the
release. Prints whether it is the final, whether its completion (each form of
question_completion.py; "punct": the closing mark Gemma predicts first; "qmark": "?" appended to
a partial without a closing mark) is the final, and how many of the first 7 reply tokens to it
and to its predicted question the final's reply accepts as stale drafts (decisions 0011, 0019).
With --stt: only whether the last partial is the final, has no closing mark, and is the final
with "?" or "." appended.
"""

import sys

from question_completion import lcp, load_prefixes, load_probe, predict


def last_blocks(nb, lag):
    ks, k = [], 7
    while k < nb:
        ks.append(k)
        k += 7 + lag
    return ks


def stt_only(paths):
    for path in paths:
        pre = load_prefixes(path)
        for lag in (0, 1):
            n = final = open_ = q_ok = dot_ok = 0
            for q in sorted(pre):
                ks = last_blocks(pre[q]["blocks"], lag)
                if ks[-1] not in pre[q]["k"]:
                    continue
                p, f = pre[q]["k"][ks[-1]][0], pre[q]["final"]
                n += 1
                final += p == f
                if p != f and p.rstrip()[-1:] not in ".?!":
                    open_ += 1
                    q_ok += p.rstrip() + "?" == f
                    dot_ok += p.rstrip() + "." == f
            print(f"{path} lag {lag}: last partial the final {final}/{n}; other, without a closing mark {open_}: "
                  f"the final with '?' {q_ok}, with '.' {dot_ok}")


def main():
    if sys.argv[1] == "--stt":
        stt_only(sys.argv[2].split(","))
        return
    pre = load_prefixes(sys.argv[1])
    _, _, turns = load_probe(sys.argv[2].split(","))
    for lag in (0, 1):
        print(f"== partials at blocks 7, 14, 21, ... plus {lag} block(s) of lag each")
        tot = {"final": 0, "turns": 0}
        stats = {r: {"hit": 0, "broke": 0, "better": 0, "worse": 0, "same": 0} for r in ("asis", "nopunct", "dropword", "punct", "qmark")}
        for q in sorted(turns):
            d = turns[q]
            nb = pre[q]["blocks"]
            ks = last_blocks(nb, lag)
            p = pre[q]["k"][ks[-1]][0]
            final = d["final"]
            tot["turns"] += 1
            tot["final"] += p == final
            base_acc = lcp(d["R"].get(p, [])[:7], d["reply"]) if p != final else None
            row = f"  turn {q:2d} block {ks[-1]:2d}/{nb}: {p!r}" + (" (the final)" if p == final else f", stale {base_acc}")
            for r in stats:
                qt = predict(d, p, r)[0]
                if p == final:
                    stats[r]["broke"] += qt != final
                    continue
                if qt == final:
                    stats[r]["hit"] += 1
                    row += f"; {r} -> the final"
                    continue
                acc = lcp(d["R"].get(qt, [])[:7], d["reply"])
                key = "better" if acc > base_acc else "worse" if acc < base_acc else "same"
                stats[r][key] += 1
                row += f"; {r} {qt!r} stale {acc}"
            print(row)
        print(f"  the last partial is the final in {tot['final']} of {tot['turns']} turns")
        for r, s in stats.items():
            print(f"  {r:<9}: of the {tot['turns'] - tot['final']} other turns, completed into the final {s['hit']}; "
                  f"its predicted reply as stale drafts better {s['better']}, the same {s['same']}, worse {s['worse']}; "
                  f"of the {tot['final']} turns whose last partial is the final, completed into another text {s['broke']}")


if __name__ == "__main__":
    main()
