"""Phonon 40m against Phonon 31M (English), decision 0018: the same sentences, voice and seed.

usage: cmp_tts.py DIR   (DIR/tts31: a copy of tts/ built with kFlowLayers = 6, its models/en the
31M checkpoint; writes DIR/cmp/: the WAVs, sentences.json, timing.json)
The sentences are those of the English benchmark replies with at least 3 words. Each is spoken
on 4 threads (first audio) and on 1 (time per frame); the WAVs are then transcribed by pk.
"""

import csv
import json
import os
import re
import subprocess
import sys

ROOT = os.path.expanduser("~/inference")


def main():
    work = sys.argv[1]
    os.makedirs(f"{work}/cmp", exist_ok=True)
    tsv = f"{ROOT}/pipeline/results/draftev/base_en.tsv"
    rows = [r for r in csv.DictReader(open(tsv), delimiter="\t") if r["turn"].isdigit()]
    sents = [s for r in rows for s in re.split(r"(?<=[.!?])\s+", r["reply"].strip()) if len(s.split()) >= 3]
    json.dump(sents, open(f"{work}/cmp/sentences.json", "w"), indent=0)
    voice = f"{ROOT}/tts/models/voices/NbpkqMVS3CJeq2j8.safetensors"  # Zoey
    models = {
        "40m": (f"{ROOT}/tts/build/p40", f"{ROOT}/tts/models/en"),
        "31m": (f"{work}/tts31/build/p40", f"{work}/tts31/models/en"),
    }
    pattern = r"(\d+) frames, ([\d.]+) s audio in (\d+) ms .*first audio ([\d.]+) ms"
    out = {}
    for i, s in enumerate(sents):
        for name, (exe, mdir) in models.items():
            for th in (4, 1):
                wav = f"{work}/cmp/{name}_{i:02d}.wav"
                cmd = [exe, "say", "--lang", "en", "--model", mdir, "--voice", voice, "--seed", "1", "--threads", str(th), "-o", wav, s]
                p = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(exe)))
                m = re.search(pattern, p.stderr + p.stdout)
                if not m:
                    sys.exit(p.stderr + p.stdout)
                out.setdefault(name, []).append(
                    {"i": i, "threads": th, "frames": int(m[1]), "audio_s": float(m[2]), "ms": int(m[3]), "first_ms": float(m[4])}
                )
        print(i, s[:60], flush=True)
    json.dump(out, open(f"{work}/cmp/timing.json", "w"))


if __name__ == "__main__":
    main()
