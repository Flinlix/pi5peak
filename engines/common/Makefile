CXX ?= g++
CXXFLAGS ?= -O3 -mcpu=cortex-a76 -std=c++17 -pthread -Wall -Wextra -Wno-unused-parameter -Werror -g
CPPFLAGS := -Iinclude
# every test step runs with a time limit (../../tools/checks/limited.py)
T := python3 ../../tools/checks/limited.py 120
SRC := $(wildcard src/*.cpp)
OBJ := $(patsubst src/%.cpp,build/%.o,$(SRC))

all: build/libcommon.a

# the compiler and its flags: everything is compiled again when they, or this file, change
build/flags: FORCE
	@mkdir -p build
	@echo '$(CXX) $(CXXFLAGS)' | cmp -s - $@ || echo '$(CXX) $(CXXFLAGS)' > $@
FORCE:

build/%.o: src/%.cpp $(wildcard include/common/*.h) Makefile build/flags | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -c $< -o $@

# the library the engines and the pipeline link
build/libcommon.a: $(OBJ)
	rm -f $@   # or the objects of removed sources would stay in it
	ar rcs $@ $^

build/pool_test: tests/pool_test.cpp build/libcommon.a
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $^ -o $@

# everything here needs no model (also run on GitHub: make test-nomodels)
test-nomodels: build/pool_test
	$(T) ./build/pool_test

test: test-nomodels

build:
	mkdir -p build

.PHONY: all test test-nomodels FORCE
