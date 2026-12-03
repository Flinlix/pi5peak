#!/bin/bash
# One evaluation at a time: onnx-asr int8 reference, own int8 encoder, then the rest of the fp32 reference.
cd "$(dirname "$0")/.."
PY=third_party/venv/bin/python
$PY research/reference/eval_ref.py int8 results/2026-11-24-ref-int8-fleurs/ref_int8_fleurs.jsonl
for p in ${PRECS:-i8256}; do build/pk eval --prec $p --threads 4 results/2026-11-24-own-i8256/own_${p}_full.jsonl; done
$PY research/reference/eval_ref.py fp32 results/2026-11-24-ref-fp32-fleurs/ref_fp32_fleurs.jsonl
