#!/bin/sh
# Download nvidia/parakeet-tdt-0.6b-v3 (CC BY 4.0) and unpack the .nemo archive into models/nemo.
# The archive comes from a fixed revision of the repository and is checked by its SHA-256, and so
# are the unpacked files (those the engine was checked with). A download goes to a .part file and
# the archive is unpacked into models/nemo.tmp: only a complete, checked result gets the final
# name, so an interrupted run is never taken for a finished one and the next run starts it again.
set -eu
cd "$(dirname "$0")/.."
REV=541d1f99c6b0c3cd0b11a95167540bb8edefd82b   # 2026-08-05
NEMO=models/parakeet-tdt-0.6b-v3.nemo
NEMO_SHA256=3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d
VOCAB=0ee587b5d4b94f48993dcccf9868ea77_tokenizer.vocab
VOCAB_SHA256=41130ff456706304a1adec782ccc9e003c4d417e8e324353d281be958cac4e17
mkdir -p models
# unpacked already: the checkpoint is there (it is moved last), and the vocabulary is whole (a short
# one, after a crash, is unpacked again)
if [ ! -f models/nemo/model_weights.ckpt ] || ! echo "$VOCAB_SHA256  models/nemo/$VOCAB" | sha256sum -c --quiet - >/dev/null 2>&1; then
    if [ ! -s $NEMO ]; then
        curl -fL --retry 3 -o $NEMO.part https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/$REV/parakeet-tdt-0.6b-v3.nemo
        echo "$NEMO_SHA256  $NEMO.part" | sha256sum -c --quiet - \
            || { rm -f $NEMO.part; echo "error: $NEMO: not the file of revision $REV (SHA-256)" >&2; exit 1; }
        mv $NEMO.part $NEMO
    fi
    rm -rf models/nemo.tmp
    mkdir models/nemo.tmp
    tar xf $NEMO -C models/nemo.tmp
    (cd models/nemo.tmp && sha256sum -c --quiet) <<'SUMS' || { echo "error: the files unpacked from $NEMO are not the ones expected (SHA-256)" >&2; exit 1; }
381d1cdc01457395bf9ca4f64a91bbe6d042b6fccd4d9aa88a52d15d63966d99  model_weights.ckpt
eadae985ef97451402be2faef3b240c2cae7d9cc0362c5bd00e64dfc4265ed09  model_config.yaml
41130ff456706304a1adec782ccc9e003c4d417e8e324353d281be958cac4e17  0ee587b5d4b94f48993dcccf9868ea77_tokenizer.vocab
eacec2b0a77f336d4a2ca4a25a7047575d3c2b74de47e997f4c205126ed3135e  902810505b78491d95378fa3000d1bc6_tokenizer.model
3cde1409fd78783a79b29ed4d32da57c746993856f7c8263bcb905d2e5839db7  ddbad8f2a94d4186963950e53809d27f_vocab.txt
SUMS
    # the checkpoint last: its presence is what marks the unpack as complete (a weight file
    # written earlier in models/nemo is kept)
    mkdir -p models/nemo
    for f in models/nemo.tmp/*; do
        [ "$f" = models/nemo.tmp/model_weights.ckpt ] || mv -f "$f" models/nemo/
    done
    mv -f models/nemo.tmp/model_weights.ckpt models/nemo/
    rm -rf models/nemo.tmp
fi
ls models/nemo/model_weights.ckpt models/nemo/*_tokenizer.vocab >/dev/null
echo "models/nemo ready"
