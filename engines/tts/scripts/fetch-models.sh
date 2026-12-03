#!/bin/sh
# Download the speech models, one per language, into models/<lang>/, and the default voice (Jette)
# from the public voice catalog: Phonon 40m for de, fr, es and pt, Phonon 31M for en (decision
# 0006: the same architecture with 6 flow layers instead of 9).
#
#   scripts/fetch-models.sh              # all five: de en fr es pt
#   scripts/fetch-models.sh de en        # only these
#
# The 40m checkpoints are gated on Hugging Face: accept the terms on each model page
# (https://huggingface.co/gradium/phonon-40m-<lang>, CC BY-NC 4.0); the read token is taken from
# $HF_TOKEN, else from ~/.cache/huggingface/token. The 31M checkpoint (gradium/phonon-31m-en,
# Apache-2.0) needs no token. The files come from a fixed revision of each repository and are
# checked by their SHA-256 (the files the engine was checked with); a file already there that is
# not that file (an older model of the language) is downloaded again. A download goes to a .part
# file that is renamed only once it is complete and checked, so an interrupted run is never taken
# for a finished one.
set -eu
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- de en fr es pt
T=""
get() { # repo lang revision file sha256 [gated]
    if [ -s "models/$2/$4" ]; then
        echo "$5  models/$2/$4" | sha256sum -c --quiet - > /dev/null 2>&1 && return 0
        echo "models/$2/$4: not the file of $1 at $3; downloading it"
    fi
    auth=""
    if [ "${6:-}" = gated ]; then
        if [ -z "$T" ]; then
            TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
            T="${HF_TOKEN:-}"
            [ -n "$T" ] || { [ -s "$TOKEN_FILE" ] && T=$(cat "$TOKEN_FILE"); } \
                || { echo "error: no Hugging Face token in HF_TOKEN or $TOKEN_FILE (the model repos are gated)" >&2; exit 1; }
        fi
        auth=$T
    fi
    mkdir -p "models/$2"
    # the token goes to curl on stdin, not on its command line, which other users can read
    { [ -z "$auth" ] || printf 'Authorization: Bearer %s\n' "$auth"; } | curl -fL --retry 3 -H @- -o "models/$2/$4.part" \
        "https://huggingface.co/$1/resolve/$3/$4" \
        || { rm -f "models/$2/$4.part"; echo "error: $1: download failed${6:+ (accepted its terms on the model page?)}" >&2; exit 1; }
    echo "$5  models/$2/$4.part" | sha256sum -c --quiet - \
        || { rm -f "models/$2/$4.part"; echo "error: models/$2/$4: not the file of revision $3 (SHA-256)" >&2; exit 1; }
    mv "models/$2/$4.part" "models/$2/$4"
}
for lang in "$@"; do
    case "$lang" in
    de) R=79cfc7b47fcfc0b666657b981eb366415023a862   # 2026-10-23
        get gradium/phonon-40m-de de $R config.json 52ce334915c1683710589f982c689c281d090a50e2f6f515099cf606014daeb3 gated
        get gradium/phonon-40m-de de $R tokenizer.json cfb2f0f21ec5a7e43549a73545af2c9a383fa931a24bad9f476aa10f4af9475f gated
        get gradium/phonon-40m-de de $R model.safetensors d46f39edb172433eaa62a06cf49d8dd448fcabb86d5ebbfa43c9f2d0e5e6dade gated ;;
    en) R=8f7a37c94a4c58b04c8287300c53f11d2e208eae   # gradium/phonon-31m-en, 2026-11-17
        get gradium/phonon-31m-en en $R config.json b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85
        get gradium/phonon-31m-en en $R tokenizer.json 691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936
        get gradium/phonon-31m-en en $R model.safetensors 8a04cf833cfe69b67c2ec968b2d31244655b9accc84ade9c0ebcc176f2074607 ;;
    fr) R=d91086970206b88efd2c88ca971d0628b5968f0f
        get gradium/phonon-40m-fr fr $R config.json 57a441f60dfa379692f31e6c47ecbddabb92b602c2b35fc39a897e6d315b6e60 gated
        get gradium/phonon-40m-fr fr $R tokenizer.json a5e8c6060bf927ed367314f21355148fdf4acff6fadb94e49c86bc7182449433 gated
        get gradium/phonon-40m-fr fr $R model.safetensors 6ca89d3f7ee732290e23d26680c523ad655b2be228849cc93a62b823857ea577 gated ;;
    es) R=e5e052b26e31abd5918ade71d3135e69d51a66f8
        get gradium/phonon-40m-es es $R config.json 353a6153d9bfacdfe9bd2426e4ae1d1c055c86a17cdb172ca3eacd1dfb454a22 gated
        get gradium/phonon-40m-es es $R tokenizer.json e6a00cd1a15986fa1e79ba338fa8174a2dd8c6c4630a66bf9c36237b2ebc4a15 gated
        get gradium/phonon-40m-es es $R model.safetensors fab5eaeda2a738dfaa8559bfca045cf4bd92fbbb98b30f85315a4d08f04a5d30 gated ;;
    pt) R=4cbfd742a1555d60eb5399c6d296e9f2e07389e9
        get gradium/phonon-40m-pt pt $R config.json 010ea22cfd3857492587e8e73d4f94d01b410b6d3ce4b3245751086d527bb287 gated
        get gradium/phonon-40m-pt pt $R tokenizer.json 3621ef39ec37357fbcf6b90cc138332917a05680c51a464a59e17570618cb306 gated
        get gradium/phonon-40m-pt pt $R model.safetensors 0476ffceef72755956bc11f47c9f4defe5c5e1b77abb45c6d6e060034dbbf4d8 gated ;;
    *) echo "error: no Phonon model for language '$lang' (de en fr es pt)" >&2; exit 1 ;;
    esac
    echo "models/$lang ready"
done
# the catalog and the default voice, from the catalog's fixed revision with their checksums
scripts/fetch-voices.sh "${VOICE_ID:-4Mn9VfG2wsLLEzi5}"   # Jette
echo "models ready"
