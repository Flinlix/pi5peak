#!/bin/bash
# One evaluation at a time: onnx-asr int8 reference, own int8 encoder, then the rest of the fp32 reference.
cd "$(dirname "$0")/.."
PY=third_party/venv/bin/python
$PY research/reference/eval_ref.py int8 results/ref_int8_fleurs.jsonl
for p in ${PRECS:-i8256}; do build/pk eval --prec $p --threads 4 results/own_${p}_full.jsonl; done
$PY research/reference/eval_ref.py fp32 results/ref_fp32_fleurs.jsonl
