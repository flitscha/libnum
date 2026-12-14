# Build libnum.so and run the tests.
#
#   make                  build the library (optimized for this machine)
#   make test             build and run tests
#   make clean            remove build artifacts
#
# Flags can be overridden on the command line, e.g.
#   make clean && make ARCH=          portable build (no CPU-specific instructions)
#   make clean && make OPT="-O0"      unoptimized, for debugging
# Changing flags does not trigger a rebuild by itself, hence the `make clean`.

CC = gcc
OPT ?= -O3
ARCH ?= -march=native

CFLAGS = $(OPT) $(ARCH) -g -Wall -Wextra -std=c11 -fPIC -fopenmp -Iinclude
LDFLAGS = -shared -fopenmp -lm

SRC = $(wildcard src/*.c)
OBJ = $(patsubst src/%.c, build/%.o, $(SRC))
LIB = build/libnum.so

all: $(LIB)

$(LIB): $(OBJ)
	$(CC) $^ -o $@ $(LDFLAGS)

# Every object also depends on the header, so editing num.h rebuilds all.
build/%.o: src/%.c include/num.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build:
	mkdir -p build

# Runs every tests/test_*.py and fails if any of them failed.
test: $(LIB)
	@fail=0; for t in tests/test_*.py; do echo "== $$t"; python3 $$t || fail=1; done; exit $$fail

clean:
	rm -rf build/*

.PHONY: all test clean

