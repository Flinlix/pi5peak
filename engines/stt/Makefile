CXX ?= g++
CXXFLAGS ?= -O3 -mcpu=cortex-a76 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter -Werror -g
# every test step runs with a time limit (../../tools/checks/limited.py): T seconds without a model, TM with one
T := python3 ../../tools/checks/limited.py 120
TM := python3 ../../tools/checks/limited.py 600
SRC := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
OBJ := $(patsubst src/%.cpp,build/%.o,$(SRC))

all: build/pk build/libpk.a build/ckpt_list

# the helpers the engines share (../common): its headers, and its library linked into each program
# its public headers (include/pk/, included as "pk/...") and the shared library's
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

build/%.o: src/%.cpp $(wildcard src/*.h include/pk/*.h) $(COMMON_H) Makefile build/flags | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -c $< -o $@

# the library the pipeline links: everything except the CLI
build/libpk.a: $(OBJ)
	rm -f $@   # or the objects of removed sources would stay in it
	ar rcs $@ $^

build/pk: src/main.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

build/ckpt_list: tools/ckpt_list.cpp build/ckpt.o
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@

build/i8_check: tests/i8_check.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@
build/i8_cold: research/microbench/i8_cold.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@
# the int8 kernel against its scalar reference and f32, then its speed hot and streamed (decision 0003)
i8-check: build/i8_check build/i8_cold
	./build/i8_check 4 c
	./build/i8_cold

build/mel_check: tests/mel_check.cpp $(OBJ) $(COMMON)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@

# the weight file mel_check loads: the first run of build/pk converts model_weights.ckpt into it
# (under a minute, once: 38 to 43 s, pipeline decision 0007; the pipeline's first run does the same)
models/nemo/pk-i8b256.pkw: | build/pk
	$(T) python3 tests/sweep_wav.py build/sweep.wav
	$(TM) ./build/pk transcribe build/sweep.wav >/dev/null

# needs the model (scripts/fetch-models.sh)
test: build/mel_check models/nemo/pk-i8b256.pkw
	$(T) python3 tests/sweep_wav.py build/sweep.wav
	$(TM) ./build/mel_check build/sweep.wav
	for q in 04 08 13; do $(TM) ./build/mel_check ../../pipeline/bench/audio/q$$q.wav || exit 1; done

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all clean test i8-check FORCE
