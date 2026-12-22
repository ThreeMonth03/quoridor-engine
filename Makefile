.DEFAULT_GOAL := build

CMAKE ?= cmake
CTEST ?= ctest
PYTHON ?= python3
CLANG_FORMAT ?= clang-format
CLANG_TIDY ?= clang-tidy
RUFF ?= ruff
BASEDPYRIGHT ?= basedpyright
NODE ?= node

GTEST_SOURCE_DIR ?=
GTEST_OVERRIDE = $(if $(GTEST_SOURCE_DIR),-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$(GTEST_SOURCE_DIR)")
SOURCE_CHECKS = $(PYTHON) contrib/lint/check_sources.py

.PHONY: build gtest pytest jstest test lint lint-coverage typecheck format tidy asan tsan perft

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

lint: lint-coverage
	$(PYTHON) contrib/lint/check_layers.py
	$(SOURCE_CHECKS) lint --clang-format "$(CLANG_FORMAT)" --node "$(NODE)"
	$(RUFF) check
	$(RUFF) format --check

lint-coverage:
	$(SOURCE_CHECKS) coverage --ruff "$(RUFF)"

typecheck:
	$(BASEDPYRIGHT) --pythonpath "$(shell $(PYTHON) -c 'import sys; print(sys.executable)')"

format:
	$(SOURCE_CHECKS) format --clang-format "$(CLANG_FORMAT)" --node "$(NODE)"
	$(RUFF) format

tidy: build
	$(SOURCE_CHECKS) tidy --clang-tidy "$(CLANG_TIDY)"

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
