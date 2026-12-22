.DEFAULT_GOAL := build

CMAKE ?= cmake
CTEST ?= ctest
PYTHON ?= python3
CLANG_FORMAT ?= clang-format
CLANG_TIDY ?= clang-tidy
RUFF ?= ruff
BASEDPYRIGHT ?= basedpyright
NODE ?= node
JSCPD ?= contrib/lint/node_modules/.bin/jscpd

PYTHON_CONFIG = -DPython_EXECUTABLE="$(shell $(PYTHON) -c 'import sys; print(sys.executable)')"
PYTHON_BUILD_OVERRIDE = $(if $(QUORIDOR_BUILD_PYTHON),-DQUORIDOR_BUILD_PYTHON=$(QUORIDOR_BUILD_PYTHON))

GTEST_SOURCE_DIR ?=
GTEST_OVERRIDE = $(if $(GTEST_SOURCE_DIR),-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$(GTEST_SOURCE_DIR)")
SOURCE_CHECKS = $(PYTHON) contrib/lint/check_sources.py

.PHONY: build gtest pytest jstest test lint lint-coverage typecheck format tidy asan tsan perft

build:
	$(CMAKE) --preset release $(GTEST_OVERRIDE) $(PYTHON_CONFIG) $(PYTHON_BUILD_OVERRIDE) \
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
	$(SOURCE_CHECKS) suppressions
	$(SOURCE_CHECKS) length
	$(PYTHON) contrib/lint/check_layers.py
	$(SOURCE_CHECKS) lint --clang-format "$(CLANG_FORMAT)" --node "$(NODE)"
	$(RUFF) check
	$(RUFF) format --check
	actionlint -shellcheck= -pyflakes=
	$(SOURCE_CHECKS) workflows
	$(JSCPD) --config contrib/lint/jscpd.json --cross-formats cpp,cpp-header --workers 1 --exit-code .
	$(SOURCE_CHECKS) unused
	complexipy . --max-complexity-allowed 15 --failed --plain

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
	$(CMAKE) --preset asan $(GTEST_OVERRIDE) $(PYTHON_CONFIG) \
		-DQUORIDOR_PYTHON_OUTPUT_DIR="$(CURDIR)/build/asan/quoridor"
	+$(CMAKE) --build --preset asan --verbose
	$(CTEST) --test-dir build/asan --output-on-failure
	$(CMAKE) -E create_symlink "$(CURDIR)/quoridor/__init__.py" build/asan/quoridor/__init__.py
	$(CMAKE) -E create_symlink "$(CURDIR)/quoridor/reference" build/asan/quoridor/reference
	# CPython keeps allocations at exit. Disable leak checks only for pytest.
	ASAN_OPTIONS=detect_leaks=0 \
		LD_PRELOAD="$$($(CXX) -print-file-name=libasan.so):$$($(CXX) -print-file-name=libstdc++.so)" \
		PYTHONPATH="$(CURDIR)/build/asan" QUORIDOR_STRICT_SKIPS=1 \
		$(PYTHON) -P -m pytest -q --capture=sys --import-mode=importlib -m "not slow" \
			tests/differential/test_bindings.py tests/nn/test_batch.py \
			tests/nn/test_encoding.py tests/nn/test_mcts.py

tsan:
	$(CMAKE) --preset tsan $(GTEST_OVERRIDE)
	+$(CMAKE) --build --preset tsan
	$(CTEST) --test-dir build/tsan --output-on-failure

perft: build
	./build/release/bin/quoridor_perft --size 9 --players 2 --walls 10 --depth 3

GCOV ?= $(shell command -v gcov-$$($(CXX) -dumpversion) || echo gcov)
COVERAGE_DIR := build/coverage
COVERAGE_BASE ?=

.PHONY: coverage coverage-report

coverage:
	$(CMAKE) --preset coverage $(GTEST_OVERRIDE) \
		-DPython_EXECUTABLE="$(shell $(PYTHON) -c 'import sys; print(sys.executable)')"
	+$(CMAKE) --build --preset coverage
	find $(COVERAGE_DIR) -name '*.gcda' -delete
	$(CTEST) --test-dir $(COVERAGE_DIR) --output-on-failure
	# Import the instrumented extension alongside links to the Python sources.
	find "$(CURDIR)/quoridor" -mindepth 1 -maxdepth 1 \
		\( -name '*.py' -o -name '*.pyi' -o -type d ! -name '__pycache__' \) \
		-exec ln -sfn -t $(COVERAGE_DIR)/quoridor {} +
	$(PYTHON) -m coverage erase --data-file=$(COVERAGE_DIR)/.coverage
	PYTHONSAFEPATH=1 PYTHONPATH="$(CURDIR)/$(COVERAGE_DIR):$(CURDIR)" \
		PYTEST_ADDOPTS=--import-mode=importlib \
		COVERAGE_FILE="$(CURDIR)/$(COVERAGE_DIR)/.coverage" \
		QUORIDOR_ENGINE="$(COVERAGE_DIR)/bin/quoridor_engine" \
		QUORIDOR_STRICT_SKIPS=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
		$(PYTHON) -m coverage run -m pytest -q
	$(PYTHON) -m coverage combine --data-file=$(COVERAGE_DIR)/.coverage
	+$(MAKE) coverage-report

coverage-report:
	$(PYTHON) -m coverage report --data-file=$(COVERAGE_DIR)/.coverage \
		--format=markdown > $(COVERAGE_DIR)/python.md
	$(PYTHON) -m coverage lcov --data-file=$(COVERAGE_DIR)/.coverage \
		-o $(COVERAGE_DIR)/python.lcov
	gcovr --root . --filter 'cpp/' --object-directory $(COVERAGE_DIR) \
		--gcov-executable "$(GCOV)" --markdown-title 'C++ coverage' \
		--markdown-summary $(COVERAGE_DIR)/cpp.md \
		--lcov $(COVERAGE_DIR)/cpp.lcov $(COVERAGE_DIR)/CMakeFiles/*/cpp
	@set -e; status=0; \
	for language in python cpp; do \
		if [ "$$language" = python ]; then printf '# Python coverage\n\n'; fi; \
		cat "$(COVERAGE_DIR)/$$language.md"; \
		if [ -n "$(COVERAGE_BASE)" ]; then \
			printf '\n## Changed lines\n\n```\n'; \
			diff-cover "$(COVERAGE_DIR)/$$language.lcov" \
				--compare-branch "$(COVERAGE_BASE)" --fail-under 80 \
				2>&1 || status=1; \
			printf '```\n'; \
		fi; \
		printf '\n'; \
	done > $(COVERAGE_DIR)/summary.md; \
	cat $(COVERAGE_DIR)/summary.md; \
	if [ -n "$$GITHUB_STEP_SUMMARY" ]; then \
		cat $(COVERAGE_DIR)/summary.md >> "$$GITHUB_STEP_SUMMARY"; \
	fi; \
	exit "$$status"
