#!/usr/bin/env python3
"""Transcribe the FLEURS test sets with onnx-asr and write JSONL. usage: eval_ref.py {fp32|int8} out.jsonl [max_per_lang]
Resumes: utterances already in out.jsonl are skipped."""

import os
import sys
import json
import glob
import time

os.environ.setdefault(
    "HF_HOME", os.path.join(os.path.dirname(__file__), "../../models/hf")
)
import onnx_asr
import soundfile as sf

q = None if sys.argv[1] == "fp32" else sys.argv[1]
# the export of the revision research/setup-reference.sh pins (a path loads it offline)
ONNX = os.path.join(os.environ["HF_HOME"], "hub/models--istupakov--parakeet-tdt-0.6b-v3-onnx/snapshots/8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce")
m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", ONNX, quantization=q)
root = os.path.join(os.path.dirname(__file__), "../../data/fleurs")
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
done = set()
if os.path.exists(sys.argv[2]):
    done = {
        json.loads(line)["id"] for line in open(sys.argv[2], encoding="utf-8") if line.strip()
    }
with open(sys.argv[2], "a", encoding="utf-8") as out:
    for lang in ("de_de", "en_us"):
        for p in sorted(glob.glob(f"{root}/{lang}/test/*.wav"))[:lim]:
            if f"{lang}/{os.path.basename(p)}" in done:
                continue
            a, sr = sf.read(p, dtype="float32")
            t0 = time.perf_counter()
            txt = m.recognize(a, sample_rate=sr)
            dt = time.perf_counter() - t0
            out.write(
                json.dumps(
                    {
                        "id": f"{lang}/{os.path.basename(p)}",
                        "text": txt,
                        "sec": dt,
                        "dur": len(a) / sr,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            out.flush()
