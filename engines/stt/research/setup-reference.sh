#!/bin/sh
# The correctness reference and speed baseline (never a runtime dependency): onnx-asr in a venv.
set -eu
cd "$(dirname "$0")/.."
python3 -m venv third_party/venv
third_party/venv/bin/pip install -q onnx-asr==0.12.0 onnxruntime==1.32.0 soundfile==0.14.0 numpy==2.5.5 huggingface_hub==2.4.0
# the onnx-asr export of the checkpoint at the revision the reference numbers were measured with
# (docs/reference/parakeet-tdt-0.6b-v3-architecture.md), for the reference scripts to load from the folder
# printed: onnx_asr.load_model given the model's name alone takes the repository's latest revision
ONNX_REV=8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce
HF_HOME=models/hf third_party/venv/bin/python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('istupakov/parakeet-tdt-0.6b-v3-onnx', revision='$ONNX_REV',
                        allow_patterns=['config.json', 'vocab.txt', 'encoder-model*', 'decoder_joint-model*']))"
echo "reference ready: third_party/venv/bin/python research/reference/eval_ref.py {fp32|int8} out.jsonl"
