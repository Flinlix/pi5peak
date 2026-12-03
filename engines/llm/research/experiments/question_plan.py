#!/usr/bin/env python3
"""Make the plan for research/experiments/question_probe.cpp from STT transcripts of audio prefixes.

usage: question_plan.py PREFIX_TSV STAGE [PROBE_OUT] > plan.tsv

PREFIX_TSV is `engines/stt/build/pk transcribe` over the benchmark's questions cut at every 80 ms block
(qNN_kKK.wav: the first KK blocks of 1280 samples, as the pipeline bench feeds them) and over the
whole files (qNN.wav: the final transcripts). Every distinct partial text a turn can have from
block 7 on (the first partial) is planned:
  stage a: completions (C) of each text in three forms (as written; without its closing
           punctuation; without its last word), and the first 8 reply tokens (R) to each text;
  stage b: the first 8 reply tokens to each predicted question of stage a's output (PROBE_OUT)
           that is not a partial text or the final already.
"""

import re
import sys

PUNCT = ".?!,;:… "


def load_prefixes(path):
    d = {}
    for line in open(path):
        p, ms, t = line.rstrip("\n").split("\t")
        m = re.search(r"q(\d\d)(?:_k(\d\d))?\.wav", p)
        q, k = int(m.group(1)), int(m.group(2)) if m.group(2) else None
        d.setdefault(q, {"k": {}, "final": None})
        if k is None:
            d[q]["final"] = (t, float(ms))
        else:
            d[q]["k"][k] = (t, float(ms))
    return d


def forms(p):
    """The completion inputs of a partial: as written, without closing punctuation, without its last word."""
    out = {"asis": p}
    s = p.rstrip(PUNCT)
    if s and s != p:
        out["nopunct"] = s
    w = s.split(" ")
    if len(w) >= 2:
        out["dropword"] = " ".join(w[:-1]).rstrip(PUNCT)
    return out


def partial_texts(turn):
    seen = []
    for k in sorted(turn["k"]):
        t = turn["k"][k][0]
        if k >= 7 and t and t not in seen:
            seen.append(t)
    return seen


def unesc(s):
    return s.replace("\\t", "\t").replace("\\n", "\n").replace("\\\\", "\\")


def main():
    d = load_prefixes(sys.argv[1])
    stage = sys.argv[2]
    done = {}
    if stage == "b":
        for line in open(sys.argv[3]):
            f = line.rstrip("\n").split("\t")
            if f[0] == "C":
                done.setdefault(int(f[1]), []).append(unesc(f[2]) + unesc(f[3]))
    for q in sorted(d):
        final = d[q]["final"][0]
        print(f"T\t{final}")
        texts = partial_texts(d[q])
        if stage == "a":
            ins = []
            for p in texts:
                for v in forms(p).values():
                    if v not in ins:
                        ins.append(v)
            for v in ins:
                print(f"C\t{v}")
            for p in texts:
                if p != final:
                    print(f"R\t{p}\t8")
        else:
            seen = set(texts) | {final}
            for t in done.get(q + 1, []):
                t = t.strip()
                # a text with a line break or a tab is never a transcript (and would break the plan)
                if t and t not in seen and "\n" not in t and "\t" not in t:
                    seen.add(t)
                    print(f"R\t{t}\t8")


if __name__ == "__main__":
    main()
