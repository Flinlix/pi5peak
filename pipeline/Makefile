# bash with pipefail: a test pipeline fails when its producer fails, not only its last command
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -ec
CXX ?= g++
CXXFLAGS ?= -O3 -mcpu=cortex-a76 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter -Werror -g
# every test step runs with a time limit (../tools/checks/limited.py): T seconds without a model, TM with one
T := python3 ../tools/checks/limited.py 120
TM := python3 ../tools/checks/limited.py 600
# the engines, each built in its own directory as a library
LIBS := ../engines/stt/build/libpk.a ../engines/llm/build/libg4.a ../engines/tts/build/libp40.a ../engines/common/build/libcommon.a
# the engines' public headers (included as pk/..., g4/..., p40/...) and their shared helpers (../engines/common)
CPPFLAGS := -I../engines/stt/include -I../engines/llm/include -I../engines/tts/include -I../engines/common/include
SRC := $(wildcard src/*.cpp)
OBJ := $(patsubst src/%.cpp,build/%.o,$(SRC))
# the engine headers the daemon includes: an object built against an older one would not match
# the rebuilt library (sizes and offsets of its types)
ENGINE_H := $(wildcard ../engines/*/src/*.h ../engines/*/include/*/*.h)
# the version, stated once in ../pyproject.toml
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' ../pyproject.toml)

all: build/pi5peak

# the libraries, and the STT and TTS command lines that tests/engines_test.py runs
engines:
	$(MAKE) -C ../engines/common build/libcommon.a
	$(MAKE) -C ../engines/stt build/libpk.a build/pk
	$(MAKE) -C ../engines/llm build/libg4.a
	$(MAKE) -C ../engines/tts build/libp40.a build/p40

$(LIBS): engines

# the compiler and its flags: everything is compiled again when they, or this file, change
build/flags: FORCE
	@mkdir -p build
	@echo '$(CXX) $(CXXFLAGS)' | cmp -s - $@ || echo '$(CXX) $(CXXFLAGS)' > $@
FORCE:

build/%.o: src/%.cpp $(wildcard src/*.h) $(ENGINE_H) Makefile build/flags | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -c $< -o $@

build/main.o: src/main.cpp $(wildcard src/*.h) $(ENGINE_H) ../pyproject.toml Makefile build/flags | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -DPI5PEAK_VERSION='"$(VERSION)"' -c $< -o $@

build/split_test: tests/split_test.cpp build/sentences.o | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

build/wake_test: tests/wake_test.cpp build/wake.o | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

# what the engines write and how they fail, without the models (decision 0042)
build/files_test: ../tests/files_test.cpp $(LIBS) $(ENGINE_H) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< $(LIBS) -ldl -o $@

# needs the models (../install.sh)
# (build/pi5peak_fail is only built: a call it wraps that was renamed shows at once, not in make failures)
# the steps that need no model (also run on GitHub), then those that do
test-nomodels: build/split_test build/wake_test build/files_test
	$(T) ./build/files_test
	$(T) ./build/split_test | diff -u tests/data/split_expected.txt -
	$(T) ./build/wake_test
	$(T) python3 tests/tool_spec_test.py
	$(T) python3 tests/client_test.py
	$(T) python3 tests/webui_unit_test.py

test: test-nomodels build/pi5peak build/pi5peak_fail
	$(TM) python3 tests/engines_test.py
	$(TM) python3 tests/adapter_test.py
	$(TM) python3 tests/webui_test.py
	$(TM) python3 tests/handsfree_test.py
	$(TM) python3 tests/handsfree_turns_test.py
	$(TM) python3 tests/interrupt_test.py
	$(TM) python3 tests/wake_word_test.py
	$(TM) python3 tests/sequence_test.py

# another program to run the bench beside (decision 0033): build/loadgen MEM CPU SECONDS
build/loadgen: research/loadgen.cpp | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@

# the daemon with failures on demand, for tests/failure_test.py only: the same objects, some calls
# sent to tests/fail_wrap.cpp by the linker
build/pi5peak_fail: tests/fail_wrap.cpp tests/fail_wrap.flags $(OBJ) $(LIBS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) tests/fail_wrap.cpp $(OBJ) $(LIBS) @tests/fail_wrap.flags -lasound -o $@

failures: build/pi5peak_fail
	python3 tests/failure_test.py

build/pi5peak: $(OBJ) $(LIBS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(OBJ) $(LIBS) -lasound -o $@

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all clean engines test failures FORCE test-nomodels
