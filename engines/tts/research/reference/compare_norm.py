#!/usr/bin/env python3
"""Compare build/norm_dump (C++ normalize_text) with the reference normalization, per language.

Usage: research/reference/compare_norm.py [lang ...]   (default: de en fr es pt)

For each language, the corpus is tests/data/norm_corpus.txt (de) or tests/data/norm_corpus_<lang>.txt, and
the reference is `reftool chunks models/<lang>/tokenizer.json <lang>`, whose JSON field
"normalized" is `Normalize::for_lang(lang).apply(line)`. Prints each mismatch and a count per
language; exits 1 when any language has a mismatch.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFTOOL = os.path.join(ROOT, "research/reference/reftool/target/release/reftool")   # research/setup-reference.sh
DUMP = os.path.join(ROOT, "build/norm_dump")
LANGS = ["de", "en", "fr", "es", "pt"]


def corpus(lang):
    name = "norm_corpus.txt" if lang == "de" else f"norm_corpus_{lang}.txt"
    return os.path.join(ROOT, "tests", "data", name)


def tokenizer(lang):
    return os.path.join(ROOT, "models", lang, "tokenizer.json")


def reference(data, lang):
    out = subprocess.run([REFTOOL, "chunks", tokenizer(lang), lang], input=data,
                         capture_output=True, check=True).stdout
    return [json.loads(line)["normalized"] for line in out.decode("utf-8").split("\n") if line]


def ours(data, lang):
    out = subprocess.run([DUMP, lang], input=data, capture_output=True, check=True).stdout
    lines = out.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    return [line.decode("utf-8") for line in lines]


def compare(lang, show):
    path = corpus(lang)
    with open(path, "rb") as f:
        data = f.read()
    inputs = [line.decode("utf-8") for line in data.split(b"\n")]
    if inputs and inputs[-1] == "":
        inputs.pop()
    ref, got = reference(data, lang), ours(data, lang)
    if len(ref) != len(got):
        print(f"{lang}: {len(ref)} reference lines but {len(got)} ours")
        return max(len(ref), len(got))
    bad = 0
    for n, (text, r, g) in enumerate(zip(inputs, ref, got), 1):
        if r != g:
            bad += 1
            if bad <= show:
                print(f"{path}:{n}: {text!r}\n  ref:  {r!r}\n  ours: {g!r}")
    print(f"{lang}: {bad} mismatches in {len(ref)} lines ({os.path.relpath(path, ROOT)})")
    return bad


def main():
    langs = sys.argv[1:] or LANGS
    for lang in langs:
        if lang not in LANGS:
            sys.exit(f"unknown language {lang!r}; expected one of {', '.join(LANGS)}")
    total = sum(compare(lang, show=50) for lang in langs)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
