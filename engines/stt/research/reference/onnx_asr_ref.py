#!/usr/bin/env python3
"""Reference transcription with onnx-asr (fp32 or int8 ONNX export of parakeet-tdt-0.6b-v3).
usage: onnx_asr_ref.py {fp32|int8} file.wav [...]   -> prints "path<TAB>seconds<TAB>text" per file"""

import os
import sys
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
for p in sys.argv[2:]:
    a, sr = sf.read(p, dtype="float32")
    t0 = time.perf_counter()
    txt = m.recognize(a, sample_rate=sr)
    dt = time.perf_counter() - t0
    print(f"{p}\t{dt:.3f}\t{txt}", flush=True)
