#!/usr/bin/env python3
"""Compare p40's sentence chunks (tokens, frames_after_eos, frame_budget) with the reference's
plan::chunks, per language.

Usage: research/reference/compare_chunks.py [lang ...]   (default: de en fr es pt)

For each language, the corpus is tests/data/norm_corpus.txt (de) or tests/data/norm_corpus_<lang>.txt;
ours is `build/p40 chunks --lang <lang>` (the model models/<lang>), the reference
`reftool chunks models/<lang>/tokenizer.json <lang>`. Prints the first mismatches and a count per
language; exits 1 when any language has a mismatch.
"""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFTOOL = os.path.join(ROOT, "research/reference/reftool/target/release/reftool")
P40 = os.path.join(ROOT, "build/p40")
LANGS = ["de", "en", "fr", "es", "pt"]


def corpus(lang):
    name = "norm_corpus.txt" if lang == "de" else f"norm_corpus_{lang}.txt"
    return os.path.join(ROOT, "tests", "data", name)


def run(cmd, data):
    out = subprocess.run(cmd, input=data, capture_output=True, check=True, cwd=ROOT).stdout
    return out.decode().split("\n")[:-1]


def compare(lang):
    path = corpus(lang)
    with open(path, "rb") as f:
        data = f.read()
    ours = run([P40, "chunks", "--lang", lang], data)
    tokenizer = os.path.join(ROOT, "models", lang, "tokenizer.json")
    ref = run([REFTOOL, "chunks", tokenizer, lang], data)
    if len(ours) != len(ref):
        print(f"{lang}: {len(ref)} reference lines but {len(ours)} ours")
        return max(len(ref), len(ours))
    bad = 0
    for i, (o, r) in enumerate(zip(ours, ref)):
        r = json.loads(r)
        o = json.loads(o)
        rc = (
            None
            if "error" in r
            else [
                {
                    "tokens": c["tokens"],
                    "fae": c["frames_after_eos"],
                    "budget": c["frame_budget"],
                }
                for c in r["chunks"]
            ]
        )
        if o != rc:
            bad += 1
            if bad <= 5:
                print(
                    "line",
                    i,
                    repr(r["text"])[:80],
                    "\n  ours",
                    str(o)[:160],
                    "\n  ref ",
                    str(rc)[:160],
                )
    print(f"{lang}: {bad} mismatches in {len(ref)} lines ({os.path.relpath(path, ROOT)})")
    return bad


def main():
    langs = sys.argv[1:] or LANGS
    for lang in langs:
        if lang not in LANGS:
            sys.exit(f"unknown language {lang!r}; expected one of {', '.join(LANGS)}")
    total = sum(compare(lang) for lang in langs)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
