#!/bin/sh
# The two model files only the baseline (research/baseline_v0.py) needs, at the revisions it was
# measured with, checked by SHA-256: llama.cpp's Q4_K_M GGUF of Gemma 4 E2B (unsloth) and the
# xn-ptts q8_0 GGUF of Phonon 40m DE (gated like the model: the Hugging Face token, taken as
# install.sh and engines/tts/scripts/fetch-models.sh take it, from $HF_TOKEN, else from
# ~/.cache/huggingface/token).
# The baseline also needs the references: ../engines/llm/research/setup-reference.sh (llama.cpp),
# ../engines/tts/research/setup-reference.sh (xn-ptts) and ../engines/stt/research/setup-reference.sh (onnx-asr).
set -eu
cd "$(dirname "$0")/../.."
TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
get() {   # repo revision file dest sha256 [auth]
    if [ ! -s "$4" ] || [ "$(sha256sum "$4" | cut -c1-64)" != "$5" ]; then
        if [ "${6:-}" = auth ]; then
            # HF_TOKEN first, so a token set for this run wins over a stored one
            T="${HF_TOKEN:-}"
            [ -n "$T" ] || { [ -s "$TOKEN_FILE" ] && T=$(cat "$TOKEN_FILE"); } \
                || { echo "error: no Hugging Face token in HF_TOKEN or $TOKEN_FILE ($1 is gated)" >&2; exit 1; }
            # the token goes to curl on stdin, not on its command line, which other users can read
            printf 'Authorization: Bearer %s\n' "$T" | curl -fL --retry 3 -H @- -o "$4.part" "https://huggingface.co/$1/resolve/$2/$3" \
                || { rm -f "$4.part"; echo "error: $1: download failed (accepted its terms on the model page?)" >&2; exit 1; }
        else
            curl -fL --retry 3 -o "$4.part" "https://huggingface.co/$1/resolve/$2/$3" \
                || { rm -f "$4.part"; echo "error: $1: download failed" >&2; exit 1; }
        fi
        [ "$(sha256sum "$4.part" | cut -c1-64)" = "$5" ] || { echo "error: $4: checksum differs" >&2; rm -f "$4.part"; exit 1; }
        mv "$4.part" "$4"
    fi
    echo "$4 ok"
}
get unsloth/gemma-4-E2B-it-GGUF 0314792d7f1f7e229411f620751375812bb9faf2 gemma-4-E2B-it-Q4_K_M.gguf \
    engines/llm/models/gemma-4-E2B-it-Q4_K_M.gguf 740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8
get gradium/phonon-40m-de 79cfc7b47fcfc0b666657b981eb366415023a862 model.q8.gguf \
    engines/tts/models/de/model.q8.gguf f8680286808bccc1a158a4ba5a2a143b17542f84023f4b7ef9f26bd0e1d08cb4 auth
