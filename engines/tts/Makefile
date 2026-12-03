# bash with pipefail: a test pipeline fails when its producer fails, not only its last command
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -ec
CXX ?= g++
CXXFLAGS ?= -O3 -mcpu=cortex-a76 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter -Werror -g
# every test step runs with a time limit (../../tools/checks/limited.py): T seconds without a model, TM with one
T := python3 ../../tools/checks/limited.py 120
TM := python3 ../../tools/checks/limited.py 600
SRC := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
OBJ := $(patsubst src/%.cpp,build/%.o,$(SRC))

all: build/p40 build/libp40.a build/tok_dump build/norm_dump

# the helpers the engines share (../common): its headers, and its library linked into each program
# its public headers (include/p40/, included as "p40/...") and the shared library's
CPPFLAGS := -Iinclude -I../common/include
COMMON := ../common/build/libcommon.a
COMMON_H := $(wildcard ../common/include/common/*.h)
$(COMMON): FORCE
	$(MAKE) -C ../common build/libcommon.a

# the compiler and its flags: everything is compiled again when they, or this file, change
build/flags: FORCE
	@mkdir -p build
	@echo '$(CXX) $(CXXFLAGS)' | cmp -s - $@ || echo '$(CXX) $(CXXFLAGS)' > $@
FORCE:

# src/*.inc: generated tables that sources include (normalize.cpp: unicode_upper.inc)
build/%.o: src/%.cpp $(wildcard src/*.h src/*.inc include/p40/*.h) $(COMMON_H) Makefile build/flags | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -c $< -o $@

# the library the pipeline links: everything except the CLI
build/libp40.a: $(OBJ)
	rm -f $@   # or the objects of removed sources would stay in it
	ar rcs $@ $^

build/p40: src/main.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

build/tok_dump: research/reference/tok_dump.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@

# kernel microbenchmarks (decision 0002)
build/bench_kernels: research/microbench/bench_kernels.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@
build/incremental_test: tests/incremental_test.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@
# first audio, extend and frame costs, and the outputs a change must keep bit for bit
build/bench_start: research/microbench/bench_start.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@
# a decode-like memory load on cores 1-3 to measure beside (decision 0011): build/membw SECONDS
build/membw: research/microbench/membw.cpp | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@
build/incremental_probe: research/experiments/incremental_probe.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@
build/voice_cache_test: tests/voice_cache_test.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@
build/q8_round_check: tests/q8_round_check.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@

# the Q8 activation rounding as lround for every
# float (decision 0009), incremental text bit for bit (decision 0005), and the text normalization of every language against the reference's output for its corpus
# (tests/data/norm_expected_<lang>.txt, written by make norm-expected); the speech is checked by
# ../../pipeline/tests/engines_test.py
NORM_LANGS := de en fr es pt
# the corpus of a language: tests/data/norm_corpus.txt (de) or tests/data/norm_corpus_<lang>.txt
NORM_CORPUS = c=tests/data/norm_corpus_$$l.txt; [ $$l != de ] || c=tests/data/norm_corpus.txt
# the steps that need no model (also run on GitHub), then those that do
test-nomodels: build/norm_dump
	for l in $(NORM_LANGS); do $(NORM_CORPUS); \
	    $(T) ./build/norm_dump $$l < $$c | diff -u tests/data/norm_expected_$$l.txt - || exit 1; \
	    echo "normalization $$l: as the reference ($$(wc -l < $$c) lines)"; done

test: test-nomodels build/incremental_test build/q8_round_check build/voice_cache_test
	$(TM) ./build/q8_round_check
	$(TM) ./build/incremental_test models/de models/voices/4Mn9VfG2wsLLEzi5.safetensors
	$(TM) ./build/voice_cache_test models/de models/voices/4Mn9VfG2wsLLEzi5.safetensors

# rewrite tests/data/norm_expected_<lang>.txt from the reference (research/setup-reference.sh), for a
# new reference commit or corpus line; research/reference/compare_norm.py compares with the reference directly
REFTOOL := research/reference/reftool/target/release/reftool
norm-expected:
	@[ -x $(REFTOOL) ] || { echo "make norm-expected needs the reference: research/setup-reference.sh" >&2; exit 1; }
	for l in $(NORM_LANGS); do $(NORM_CORPUS); \
	    $(REFTOOL) chunks models/$$l/tokenizer.json $$l < $$c \
	    | python3 -X utf8 -c 'import json, sys; [print(json.loads(j)["normalized"]) for j in sys.stdin if j.strip()]' \
	    > tests/data/norm_expected_$$l.txt || exit 1; done

bench-kernels: build/bench_kernels
	./build/bench_kernels

build/norm_dump: tests/norm_dump.cpp build/normalize.o
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all clean bench-kernels test norm-expected FORCE test-nomodels
