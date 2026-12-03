# bash with pipefail: a test pipeline fails when its producer fails, not only its last command
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -ec
CXX ?= g++
CXXFLAGS ?= -O3 -mcpu=cortex-a76 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter -Werror
# every test step runs with a time limit (../../tools/checks/limited.py): T seconds without a model, TM with one
T := python3 ../../tools/checks/limited.py 120
TM := python3 ../../tools/checks/limited.py 600
# research build (make clean && make RESEARCH=1): the hooks behind 0005 and 0008, never shipped
ifdef RESEARCH
CXXFLAGS += -DG4_RESEARCH
endif
SRC := src/gguf.cpp src/tokenizer.cpp src/threadpool.cpp src/kernels.cpp src/model.cpp src/session.cpp src/session_reply.cpp src/session_tools.cpp src/mtp.cpp src/weightfile.cpp src/tools.cpp
OBJ := $(SRC:src/%.cpp=build/obj/%.o)

all: build/g4 build/libg4.a build/gen_test build/tok_dump build/session_test build/spec_test build/ppl build/prof_one

# the helpers the engines share (../common): its headers, and its library linked into each program
# its public headers (include/g4/, included as "g4/...") and the shared library's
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

build/obj/%.o: src/%.cpp src/*.h include/g4/*.h $(COMMON_H) Makefile build/flags
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -c $< -o $@

# the library the pipeline links (everything but the CLI and the socket server)
build/libg4.a: $(OBJ)
	rm -f $@   # or the objects of removed sources would stay in it
	ar rcs $@ $^

build/g4: src/main.cpp src/server.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

build/gen_test: tests/gen_test.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

build/tok_dump: tests/tok_dump.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

build/session_test: tests/session_test.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
# the real session, tools and JSON with a stand-in for the model
build/turns_test: tests/turns_test.cpp $(addprefix build/obj/,session.o session_reply.o session_tools.o tools.o threadpool.o weightfile.o) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
build/spec_test: tests/spec_test.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
build/ppl: research/reference/ppl.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
build/tools_unit: tests/tools_unit.cpp build/obj/tools.o $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@
# tool format against the chat template (needs python3-jinja2)
tools-check: build/tools_unit
	$(T) python3 tests/tools_render_ref.py docs/reference/gemma4-chat-template.jinja tests/data/tools.json tests/data/calls.json | $(T) ./build/tools_unit tests/data/tools.json tests/data/calls.json
build/tool_test: tests/tool_test.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
# tool turns with the real model, cache against the chat template (needs python3-jinja2)
tool-test: build/tool_test
	$(TM) ./build/tool_test models/gemma4-e2b.g4w | $(TM) python3 tests/tool_check.py docs/reference/gemma4-chat-template.jinja
build/prof_one: research/microbench/prof_one.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
# microbenchmarks behind numbers in the decisions (run by hand: build/gemv_bw THREADS, build/gemm_bw THREADS,
# build/draft_time models/gemma4-e2b.g4w)
# tree drafting against the chain (decision 0014): build/tree_probe models/gemma4-e2b.g4w
# bench/tree_probe_system.txt bench/tree_probe_questions.txt
# a provably exact LM-head screen (decision 0018): build/screen_bound_probe models/gemma4-e2b.g4w
# STATES.f32 (final hidden states from a research build's G4_DUMP_H)
build/screen_bound_probe: research/experiments/screen_bound_probe.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
build/tree_probe: research/experiments/tree_probe.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
# forward time by shape at a cache position, the pipeline's threads; --dump for bitwise checks:
# build/fwd_bench models/gemma4-e2b.g4w 2400 15 1 2 3 4 5 12:5:4
build/fwd_bench: research/microbench/fwd_bench.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
# page faults per reply (decision 0030): build/faults models/gemma4-e2b.g4w bench/conversation.txt 2000
build/faults: tests/faults.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
# Q4 block scales in 12 bits, the GEMV against today's layout (decision 0029): build/scale_bw [models/gemma4-e2b.g4w]
build/scale_bw: research/microbench/scale_bw.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
build/draft_time: research/microbench/draft_time.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
build/pool_test: tests/pool_test.cpp build/obj/threadpool.o
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
build/gemm_bw: research/microbench/gemm_bw.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
build/gemv_bw: research/microbench/gemv_bw.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@
bench-kernels: build/draft_time build/gemm_bw build/gemv_bw build/fwd_bench

# needs models/gemma4-e2b.g4w; tokenizer check against llama.cpp needs `make ref`
# the steps that need no model (also run on GitHub), then those that do
test-nomodels: build/pool_test build/turns_test tools-check
	$(T) ./build/pool_test
	$(T) ./build/turns_test

test: test-nomodels build/session_test build/tok_dump build/g4
	$(TM) ./build/session_test models/gemma4-e2b.g4w
	$(TM) python3 tests/replies_test.py

# reference tools linked against llama.cpp (validation only)
LLAMA := third_party/llama.cpp
REFFLAGS := -O2 -std=c++17 -w -I$(LLAMA)/include -I$(LLAMA)/ggml/include -L$(LLAMA)/build/bin -lllama -lggml -lggml-base -Wl,--disable-new-dtags,-rpath,$(CURDIR)/$(LLAMA)/build/bin
ref: build/llama_ttfs build/llama_gen build/tok_ref build/llama_ppl
# order-only: on a fresh clone `make ref` comes before any engine build has made build/
build: ; mkdir -p build
build/llama_ttfs: research/reference/llama_ttfs.cpp | build ; $(CXX) $< $(REFFLAGS) -o $@
build/llama_gen: research/reference/llama_gen.cpp | build ; $(CXX) $< $(REFFLAGS) -o $@
build/tok_ref: research/reference/tok_ref.cpp | build ; $(CXX) $< $(REFFLAGS) -o $@
build/llama_ppl: research/reference/llama_ppl.cpp | build ; $(CXX) $< $(REFFLAGS) -o $@
# the tokenizer against llama.cpp's on both corpora (needs research/setup-reference.sh and make ref)
tok-check: build/tok_dump build/tok_ref
	for c in tests/data/tok_corpus.txt tests/data/tok_corpus_unicode.txt; do \
	  ./build/tok_dump models/gemma-4-E2B-it-Q4_0.gguf $$c > build/tok_ours.txt && \
	  ./build/tok_ref models/gemma-4-E2B-it-Q4_0.gguf $$c > build/tok_ref.txt && \
	  cmp build/tok_ours.txt build/tok_ref.txt && echo "$$c: identical to llama.cpp" || exit 1; done

clean: ; rm -rf build
.PHONY: all ref clean bench-kernels tok-check test tools-check tool-test FORCE test-nomodels
