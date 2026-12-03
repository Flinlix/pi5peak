#!/bin/bash
# Encoder timing on ~4 s questions with any running evaluation paused (one benchmark at a time).
# usage: research/bench_enc.sh PREC [threads]  -> stage profile of the 5th of 5 runs per file
cd "$(dirname "$0")/.."
[ -z "$PAUSED" ] && PAUSED=1 exec research/paused.sh "$0" "$@"
for f in de_de/test/16685090897367040825 de_de/test/14127459823697664767; do
  echo "== $f"
  STT_PROF=1 STT_REPS=5 ${BIN:-build/pk} enc --prec $1 --threads ${2:-4} data/fleurs/$f.wav /dev/null 2>&1 | grep -v "^load"
done
