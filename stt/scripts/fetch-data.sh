#!/bin/sh
# FLEURS test sets (de_de, en_us: 862 + 647 utterances) for tools/wer.py and `pk eval`, from a
# fixed revision of the dataset and checked by SHA-256: the files the published WER numbers were
# measured on (the dataset's main branch on 2026-11-24). A download goes to a .part file that is
# renamed only once it is complete and checked, and the audio is unpacked into test.part/, which
# becomes test/ only once the archive is unpacked whole, so an interrupted run is never taken for
# a finished one.
set -eu
cd "$(dirname "$0")/.."
R=70bb2e84b976b7e960aa89f1c648e09c59f894dd   # 2026-05-15
URL=https://huggingface.co/datasets/google/fleurs/resolve/$R/data
get() { # url dest sha256
    [ -s "$2" ] && return 0
    curl -fL --retry 3 -o "$2.part" "$1" || { rm -f "$2.part"; echo "error: $1: download failed" >&2; exit 1; }
    echo "$3  $2.part" | sha256sum -c --quiet - \
        || { rm -f "$2.part"; echo "error: $2: not the file of revision $R (SHA-256)" >&2; exit 1; }
    mv "$2.part" "$2"
}
fleurs() { # lang utterances tsv-sha256 archive-sha256
    d=data/fleurs/$1
    mkdir -p "$d"
    get "$URL/$1/test.tsv" "$d/test.tsv" "$3"
    if [ ! -d "$d/test" ]; then
        get "$URL/$1/audio/test.tar.gz" "$d/test.tar.gz" "$4"
        rm -rf "$d/test.part"
        mkdir "$d/test.part"
        tar xzf "$d/test.tar.gz" -C "$d/test.part"   # the archive holds one folder, test/
        mv "$d/test.part/test" "$d/test"
        rmdir "$d/test.part"
        rm "$d/test.tar.gz"   # 290 to 570 MB, unpacked now
    fi
    # a folder an older version of this script left half unpacked is not taken for the test set
    n=$(ls "$d/test" | wc -l)
    [ "$n" = "$2" ] || { echo "error: $d/test has $n files, not $2: remove it and run again" >&2; exit 1; }
    echo "$1: $n files"
}
fleurs de_de 862 82fab72c58a347345675c238f2492bb997105a4ab45d69e2a2b34ed29082fa97 \
    e86b42dfcdef749926cd92135045f87c25966c09e50d01c401adb04ee7d8628f
fleurs en_us 647 74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca \
    d9c2e37b41aacd41bc283554a0a82b5476b36887049774ecb2819dcaaa55a356
