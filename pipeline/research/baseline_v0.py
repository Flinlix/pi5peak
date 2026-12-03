#!/usr/bin/env python3
"""Baseline v0 for the benchmark questions: onnx-asr int8 (STT), then llama.cpp (Gemma 4 E2B
Q4_K_M, conversation KV reuse, time to first sentence), then xn-ptts (first audio of that
sentence), one after another, each with the whole CPU. TTFA_v0 = STT + LLM first sentence +
TTS first chunk (+ 0 device delay, as the null sink). Writes results/2026-11-24-baseline-v0/baseline_v0.tsv.

Prerequisites: research/fetch_baseline_models.sh (the two GGUF files) and the three references it
names."""

import glob
import json
import os
import re
import subprocess
import sys
import time

root = os.path.dirname(os.path.abspath(__file__)) + "/.."
inf = os.path.abspath(root + "/..")
SYSTEM = (
    "Du bist ein freundlicher Sprachassistent. Antworte kurz, in ganzen Sätzen und auf Deutsch. "
    "Verwende keine Aufzählungen, kein Markdown und keine Emojis."
)
wavs = sorted(glob.glob(root + "/bench/audio/q*.wav"))

# 1 STT: onnx-asr int8 in the stt reference venv
stt_py = f"""
import json, sys, time, onnx_asr, soundfile as sf, os
os.environ.setdefault("HF_HOME", "{inf}/engines/stt/models/hf")
m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", "{inf}/engines/stt/models/hf/hub/models--istupakov--parakeet-tdt-0.6b-v3-onnx/snapshots/8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce", quantization="int8")   # the revision engines/stt/research/setup-reference.sh pins
a, sr = sf.read(sys.argv[1], dtype="float32"); m.recognize(a, sample_rate=sr)   # warm-up
for p in sys.argv[1:]:
    a, sr = sf.read(p, dtype="float32")
    t0 = time.perf_counter(); txt = m.recognize(a, sample_rate=sr); dt = time.perf_counter() - t0
    print(json.dumps({{"wav": p, "text": txt, "ms": dt * 1000}}, ensure_ascii=False), flush=True)
"""
env = dict(os.environ, HF_HOME=f"{inf}/engines/stt/models/hf")
out = subprocess.run(
    [f"{inf}/engines/stt/third_party/venv/bin/python", "-c", stt_py] + wavs,
    capture_output=True,
    text=True,
    env=env,
    check=True,
).stdout
stt = [json.loads(line) for line in out.splitlines() if line.startswith("{")]

# 2 LLM: llama.cpp over the same conversation
conv = root + "/results/2026-11-24-baseline-v0/baseline_v0_conversation.txt"
with open(conv, "w", encoding="utf-8") as f:
    f.write("#system " + SYSTEM + "\n")
    for s in stt:
        f.write(s["text"].replace("\n", " ") + "\n")
llm = subprocess.run(
    [
        f"{inf}/engines/llm/build/llama_ttfs",
        f"{inf}/engines/llm/models/gemma-4-E2B-it-Q4_K_M.gguf",
        conv,
        "2",
        "4",
        "120",
    ],
    capture_output=True,
    text=True,
    check=True,
    env=dict(os.environ, LD_LIBRARY_PATH=f"{inf}/engines/llm/third_party/llama.cpp/build/bin"),
).stdout
rows = [line.split("\t") for line in llm.splitlines() if re.match(r"^\d+\t", line)]


# 3 TTS: xn-ptts first audio of the first sentence (q8_0, 4 threads)
def first_sentence(t):
    m = re.search(r"^.*?[^\d][.!?](\s|$)", t)
    return m.group(0).strip() if m else t.strip()


ptts = f"{inf}/engines/tts/third_party/xn-ptts/target/release/ptts"
tts_ms = []
for r in rows:
    s = first_sentence(r[7])
    t0 = time.perf_counter()
    p = subprocess.run(
        [
            ptts,
            "-m",
            f"{inf}/engines/tts/models/de",
            "--weights",
            "model.q8.gguf",
            "--quant",
            "q8_0",
            "--threads",
            "4",
            "--lang",
            "de",
            "-v",
            f"{inf}/engines/tts/models/voices/4Mn9VfG2wsLLEzi5.safetensors",
            "-o",
            "/tmp/v0_tts.wav",
            s,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"first[ _]chunk[^0-9]*([0-9.]+)\s*ms", p.stderr + p.stdout, re.I)
    if not m:   # never guess a measurement
        sys.exit(f"xn-ptts reported no first-chunk time for {s!r}:\n{p.stderr[-500:]}")
    tts_ms.append(float(m.group(1)))

with open(root + "/results/2026-11-24-baseline-v0/baseline_v0.tsv", "w", encoding="utf-8") as f:
    f.write("turn\tstt_ms\tllm_ttfs_ms\ttts_first_ms\tTTFA_ms\ttranscript\treply\n")
    tot = []
    for i, (s, r, t) in enumerate(zip(stt, rows, tts_ms)):
        ttfa = s["ms"] + float(r[4]) + t
        tot.append(ttfa)
        f.write(
            f"{i + 1}\t{s['ms']:.0f}\t{r[4]}\t{t:.0f}\t{ttfa:.0f}\t{s['text']}\t{r[7]}\n"
        )
    tot.sort()
    f.write(
        f"MEDIAN TTFA_v0 {tot[len(tot) // 2]:.0f} ms (STT {sorted(x['ms'] for x in stt)[len(stt) // 2]:.0f}, LLM TTFS {sorted(float(r[4]) for r in rows)[len(rows) // 2]:.0f}, TTS {sorted(tts_ms)[len(tts_ms) // 2]:.0f})\n"
    )
print(open(root + "/results/2026-11-24-baseline-v0/baseline_v0.tsv").read())
