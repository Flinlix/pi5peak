#!/bin/sh
# The correctness reference and baseline (never a runtime dependency): llama.cpp at the commit the
# engine was checked against, built with its shared libraries, then the reference tools that link
# it (make ref: build/llama_ttfs, build/llama_gen, build/tok_ref, build/llama_ppl).
# Afterwards: make tok-check (the tokenizer against llama.cpp's on both corpora).
# Needs cmake and ninja-build (sudo apt install cmake ninja-build), which ../../install.sh does not
# install, as the pipeline does not need them.
set -eu
cd "$(dirname "$0")/.."
for t in cmake ninja; do
    command -v $t >/dev/null || { echo "error: $t is not installed: sudo apt install cmake ninja-build" >&2; exit 1; }
done
LLAMA_COMMIT=c74c71a6f7a0b06df30f979520e5d9a86a4d60ad   # 2026-11-23
if [ ! -d third_party/llama.cpp/.git ]; then
    mkdir -p third_party
    git clone https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
fi
git -C third_party/llama.cpp checkout -q "$LLAMA_COMMIT"
# a build made in another place keeps that place's paths: start it again
if [ -f third_party/llama.cpp/build/CMakeCache.txt ] && ! grep -q "CMAKE_HOME_DIRECTORY:INTERNAL=$(pwd)/third_party/llama.cpp\$" third_party/llama.cpp/build/CMakeCache.txt; then
    rm -rf third_party/llama.cpp/build
fi
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build third_party/llama.cpp/build -j4
make ref
echo "reference ready: make tok-check"
