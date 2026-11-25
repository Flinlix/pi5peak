#!/usr/bin/env bash
# Download the files the engine is built from (public, not gated):
#  - the QAT Q4_0 GGUF of Gemma 4 E2B-it (weights + tokenizer)
#  - the matching QAT MTP drafter ("assistant") safetensors, which carries the centroid head
# Each comes from a fixed revision of its repository and is checked by its SHA-256 (the files the
# engine was checked with), so an upstream re-upload cannot change an install unnoticed.
set -euo pipefail
cd "$(dirname "$0")/.."
GGUF_REV=2a8538c2e2d4687953a86c422c7c623cfd022880      # ggml-org/gemma-4-E2B-it-GGUF, 2026-11-12
DRAFTER_REV=ebc7e1a211354561464cb82ed6d886792138dcb6   # google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant, 2026-07-20
mkdir -p models/assistant
get() { # repo revision file dest sha256
  [ -s "$4" ] && return 0
  curl -fL --retry 3 -o "$4.part" "https://huggingface.co/$1/resolve/$2/$3"
  echo "$5  $4.part" | sha256sum -c --quiet - \
    || { rm -f "$4.part"; echo "error: $4: not the file of $1 at $2 (SHA-256)" >&2; exit 1; }
  mv "$4.part" "$4"
}
get ggml-org/gemma-4-E2B-it-GGUF $GGUF_REV gemma-4-E2B-it-Q4_0.gguf models/gemma-4-E2B-it-Q4_0.gguf \
  8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52
get google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant $DRAFTER_REV model.safetensors models/assistant/model.safetensors \
  28b11aa1fef73e655107984e0024ed1b149df4b8b36dcb95f27cca603eabc960
