#!/bin/sh
# The correctness reference (never a runtime dependency): the xn-ptts runtime at the commit the
# engine was checked against, its CLI (the speed baseline, pipeline/research/baseline_v0.py) and
# research/reference/reftool (dumps of its normalization, tokens and chunks for research/reference/compare_norm.py and
# research/reference/compare_chunks.py). Needs Rust (apt install cargo, or rustup); rustc 1.100 was used.
set -eu
cd "$(dirname "$0")/.."
XN_COMMIT=45432e010d37f3d8aede95022718d7b0c3da4aca   # 2026-11-23
if [ ! -d third_party/xn-ptts/.git ]; then
    mkdir -p third_party
    git clone https://github.com/gradium-ai/xn-ptts.git third_party/xn-ptts
fi
git -C third_party/xn-ptts checkout -q "$XN_COMMIT"
(cd third_party/xn-ptts && RUSTFLAGS="-C target-cpu=native" cargo build --release -p ptts)
(cd research/reference/reftool && cargo build --release)
# what the comparisons run on our side (the root make and install.sh build neither norm_dump nor
# a fresh p40 for them)
make build/norm_dump build/p40
echo "reference ready: python3 research/reference/compare_norm.py; python3 research/reference/compare_chunks.py"
