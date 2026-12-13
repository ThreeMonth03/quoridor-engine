.DEFAULT_GOAL := build

CMAKE ?= cmake
CTEST ?= ctest
PYTHON ?= python3
CLANG_FORMAT ?= clang-format
CLANG_TIDY ?= clang-tidy
RUFF ?= ruff
NODE ?= node

GTEST_SOURCE_DIR ?=
GTEST_OVERRIDE = $(if $(GTEST_SOURCE_DIR),-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$(GTEST_SOURCE_DIR)")
CPP_FILES = $(shell find cpp gtests -type f \( -name '*.cpp' -o -name '*.hpp' \) | sort)
TIDY_FILES = $(shell find cpp -type f -name '*.cpp' | sort)

.PHONY: build gtest pytest jstest test lint format tidy asan tsan perft

build:
	$(CMAKE) --preset release $(GTEST_OVERRIDE) \
		-DPython_EXECUTABLE="$(shell $(PYTHON) -c 'import sys; print(sys.executable)')" \
		-DQUORIDOR_PYTHON_OUTPUT_DIR="$(CURDIR)/quoridor"
	+$(CMAKE) --build --preset release

gtest: build
	$(CTEST) --test-dir build/release --output-on-failure

pytest:
	$(PYTHON) -m pytest -q

jstest:
	$(NODE) --test tests/ui/*.cjs

test: gtest
	+$(MAKE) pytest
	+$(MAKE) jstest

lint:
	$(PYTHON) contrib/lint/check_layers.py
	$(CLANG_FORMAT) --dry-run -Werror $(CPP_FILES)
	$(RUFF) check
	$(RUFF) format --check

format:
	$(CLANG_FORMAT) -i $(CPP_FILES)
	$(RUFF) format

tidy: build
	$(CLANG_TIDY) -p build/release $(TIDY_FILES)

asan:
	$(CMAKE) --preset asan $(GTEST_OVERRIDE)
	+$(CMAKE) --build --preset asan
	$(CTEST) --test-dir build/asan --output-on-failure

tsan:
	$(CMAKE) --preset tsan $(GTEST_OVERRIDE)
	+$(CMAKE) --build --preset tsan
	$(CTEST) --test-dir build/tsan --output-on-failure

perft: build
	./build/release/bin/quoridor_perft --size 9 --players 2 --walls 10 --depth 3
