#!/usr/bin/env python3
"""The speech engines against their recorded outputs: both are deterministic, so any change to
what they compute shows here.

- STT: the 15 benchmark questions (bench/audio) must give exactly the transcripts in
  tests/expected/stt_bench.tsv (int8 encoder, as the pipeline runs it).
- TTS: one sentence with a fixed seed must give exactly the same samples (the WAV's SHA-256),
  on 1 and on 4 threads.

The samples are those of the normal build: how the compiler joins multiplications and additions
(-ffp-contract) changes their last bits. With PI5PEAK_OTHER_BUILD=1 (tools/checks/sanitize.py) they are only
compared between 1 and 4 threads.

After a deliberate change to an engine, write the new outputs with --update and say why in the
commit.
"""
import hashlib
import itertools
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PIPE = os.path.join(ROOT, "pipeline")
STT_EXPECTED = os.path.join(PIPE, "tests", "expected", "stt_bench.tsv")
TTS_TEXT = "Die Hauptstadt von Australien ist Canberra."
TTS_SHA256 = "2a489cc4c3f1fa90eb359540c5c143420e6435a4a66aca97ff1bfd26635ed7c6"
update = "--update" in sys.argv
fails = 0


def stt() -> list[str]:
    wavs = sorted(f for f in os.listdir(os.path.join(PIPE, "bench", "audio")) if f.startswith("q") and f.endswith(".wav"))
    out = subprocess.run([os.path.join(ROOT, "engines", "stt", "build", "pk"), "transcribe"] + [os.path.join(PIPE, "bench", "audio", w) for w in wavs],
                         cwd=os.path.join(ROOT, "engines", "stt"), capture_output=True, text=True, check=True).stdout
    return [os.path.basename(line.split("\t")[0]) + "\t" + line.split("\t")[2] for line in out.splitlines() if line.count("\t") >= 2]


def tts(threads: int) -> str:
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "t.wav")
        subprocess.run([os.path.join(ROOT, "engines", "tts", "build", "p40"), "say", "--seed", "7", "--threads", str(threads), "-o", wav, TTS_TEXT],
                       cwd=os.path.join(ROOT, "engines", "tts"), capture_output=True, check=True,
                       env={**os.environ, "XDG_CACHE_HOME": d})   # the voice is prepared anew, so the samples cover that too
        return hashlib.sha256(open(wav, "rb").read()).hexdigest()


got = stt()
if update:
    open(STT_EXPECTED, "w", encoding="utf-8").write("\n".join(got) + "\n")
want = open(STT_EXPECTED, encoding="utf-8").read().splitlines()
for w, g in itertools.zip_longest(want, got):
    if w != g:
        fails += 1
        print(f"FAIL stt: want {w!r}, got {g!r}")
print(f"stt: {max(0, len(want) - fails)} of {len(want)} transcripts as recorded")

hashes = {t: tts(t) for t in (1, 4)}
if update:
    print(f"tts: set TTS_SHA256 = {hashes[1]!r} in {__file__}")
other_build = os.environ.get("PI5PEAK_OTHER_BUILD") == "1"
want_tts, source = (hashes[1], "1 thread") if other_build else (TTS_SHA256, "recorded")
for t, h in hashes.items():
    if h != want_tts:
        fails += 1
        print(f"FAIL tts on {t} thread(s): sha256 {h}, {source} {want_tts}")
if all(h == want_tts for h in hashes.values()):
    print("tts: the same samples on 1 and 4 threads" + (" (another build: not compared with the recorded ones)" if other_build else " as recorded"))
print("PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
