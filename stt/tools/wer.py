#!/usr/bin/env python3
"""WER of hypotheses against FLEURS references.
usage: wer.py hyp.jsonl [hyp2.jsonl]   (lines: {"id": "de_de/123.wav", "text": "..."})
Both sides are normalized the same way: lowercase, punctuation removed (apostrophes and hyphens
inside words become spaces), whitespace collapsed. Prints WER per language; with two files also
the number of utterances whose normalized transcripts differ."""

import json
import re
import sys
import unicodedata
import csv
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/fleurs")


def norm(s):
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s]|_", " ", s)
    return " ".join(s.split())


def refs():
    r = {}
    for lang in ("de_de", "en_us"):
        for row in csv.reader(
            open(f"{ROOT}/{lang}/test.tsv", encoding="utf-8"),
            delimiter="\t",
            quoting=csv.QUOTE_NONE,
        ):
            r[f"{lang}/{row[1]}"] = row[2]
    return r


def ed(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def load(p):
    return {j["id"]: j["text"] for j in map(json.loads, open(p, encoding="utf-8"))}


R = refs()
hyps = [load(p) for p in sys.argv[1:]]
for k, h in enumerate(hyps):
    for lang in ("de_de", "en_us"):
        ids = [i for i in h if i.startswith(lang)]
        if not ids:
            continue
        e = n = 0
        for i in ids:
            rw, hw = norm(R[i]).split(), norm(h[i]).split()
            e += ed(rw, hw)
            n += len(rw)
        print(f"{sys.argv[1 + k]}: {lang} {len(ids)} utts, WER {100 * e / n:.2f}%")
if len(hyps) == 2:
    common = set(hyps[0]) & set(hyps[1])
    diff = [i for i in sorted(common) if norm(hyps[0][i]) != norm(hyps[1][i])]
    print(f"{len(diff)} of {len(common)} utterances differ after normalization")
    for i in diff[:10]:
        print(" ", i, "|", hyps[0][i], "|", hyps[1][i])
