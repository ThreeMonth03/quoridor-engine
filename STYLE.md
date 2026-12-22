# Code and documentation style

These conventions make the project easier to maintain and hand off. Follow
`.editorconfig`, `.clang-format`, `.clang-tidy`, the Ruff settings in
`pyproject.toml`, the pinned tool versions, and CI for mechanical rules.
Assess responsibility boundaries, naming, and clarity during review.
Read nearby code before editing and leave unrelated files as they are.

## Files and directories

- Organize directories by domain. Name each file for its responsibility
  within its directory and omit the parent directory prefix. Examples include
  `cpp/quoridor/rules/state.hpp` and `quoridor/reference/rules.py`.
- Put C++ tests in `gtests/` and Python tests in `tests/`. Keep the `test_`
  prefix used for discovery. Name C++ tests by layer, for example
  `gtests/test_rules_state.cpp`.
- Use UTF-8, LF line endings, and four spaces for indentation. Do not use
  tabs except in the Makefile. `.editorconfig` records these settings for
  every editor, so source files carry no vim modelines. Use only ASCII in
  C++ and Python source. Write project text in
  English and reserve Chinese for discussion.

## C++

These conventions follow [SOLVCON STYLE.md](https://github.com/solvcon/solvcon/blob/master/STYLE.md).

- Use C++20 and `#pragma once` in headers. Always use angle brackets for
  includes, as in `#include <quoridor/rules/state.hpp>`.
- Keep dependency direction from QTP to search to rules. QTP can also
  use rules directly. The neural-network encoding (`nn`) uses rules only,
  and Monte Carlo tree search (`mcts`) uses nn and rules. The Python
  wrappers can use every library layer, and executable entry points live
  in `cpp/binary/`. `make lint` runs
  `contrib/lint/check_layers.py` to check direct includes.
- Put all code in the `quoridor` namespace and implementation details in
  `quoridor::detail`. Restrict `using namespace` to function scope and never
  use `using namespace std;`.
- Use `snake_case` for functions and variables, `CamelCase` for classes,
  `UPPER_CASE` for constants, and `snake_case_type` for type aliases. Do not use
  single-character names. The short names `it` and `jt` are allowed for loop
  counters.
- Prefix class data members with `m_`. Leave POD struct members unprefixed.
  Prefer same-name accessors such as `int size() const { return m_size; }`.
- Add closing markers to classes and namespaces, as in
  `}; /* end class GameState */` and `} /* end namespace quoridor */`.
- Follow the rule of five. Explicitly declare defaulted constructors and
  assignment operators together.
- Keep one-line accessors inside the class. Define all other function bodies
  outside the class declaration.
- Do not allocate on the heap in hot paths such as move generation, path
  checks, and MCTS. For containers with a fixed upper bound, use `std::array`
  or a `small_vector`-like structure.
- Compile cleanly with `-Wall -Wextra -Wpedantic -Wshadow -Werror` and pass
  the sanitizer build (ASan and UBSan).
- Follow `.clang-format` for formatting (`make lint` checks it, `make format`
  applies it). `.clang-tidy` enforces the naming rules above together with
  the `bugprone`, `performance` and `modernize` checks (`make tidy`).
  Test-specific settings live in `gtests/.clang-tidy`. The standalone
  CodinGame bot uses C++17 and stays in one file.

## Python

- Use four-space indentation, double quotes, and a 79-character line limit.
  Check these with the Ruff formatter and E501.
- Use `snake_case` for functions and variables, `CamelCase` for classes, and
  `UPPER_CASE` for constants.
- Make dependencies clear in imports. Do not use wildcard imports. Keep
  package initializers lightweight. Do not load models or acquire GPU
  resources at import time.
- Extract decisions, validation, and state transitions from I/O when the
  logic can be understood and tested independently. Do not create a class,
  file, or generic utility module for every helper.
- Prioritize type annotations on cross-module interfaces and important state.
- Run `make typecheck` with the basedpyright version pinned in
  `contrib/ci/requirements.in`. Keep `quoridor/_core.pyi` in sync with
  the C++ binding.

The Ruff settings in `pyproject.toml` enable `E4`, `E7`, `E9`, `F`, `E501`,
`B`, `I`, `N`, `UP`, `BLE`, `DTZ`, `PLE`, `PGH`, `C4`, `RET`, `PIE`, `ARG`,
`SIM`, `TRY`, `PTH`, `PLW`, `PERF`, `LOG`, `G`, `ASYNC`, `NPY`, `FURB`,
and `ERA`. The individual rules are `C901`, `PLR0913`, `RUF006`, `RUF008`,
`RUF012`, `RUF024`, `RUF100`, `S102`, `S113`, `S307`, `S602`, `S604`,
`S608`, `INT001`, `INT002`, and `INT003`. McCabe complexity is limited to
10 and functions may take up to seven arguments. When code exceeds a limit,
split it by responsibility.

- `TRY003` stays off so an exception can include a clear message at the
  point where it is raised.
- `TRY301` stays off because local validation can share the error handler
  for the operation it guards.
- `S101` stays off so tests can use `assert`.

`make lint` runs `contrib/lint/check_sources.py suppressions` to reject
`noqa` and other inline lint, type, formatting, and coverage suppressions in
tracked source files. Fix the reported issue in the source.

## Lint limits

- Actionlint 1.7.12 and offline zizmor check workflows. Install actionlint
  on PATH. Zizmor also checks composite actions. Both must report zero
  findings.
- Vulture rejects unused Python code at 80% confidence or higher.
  Complexipy limits Python cognitive complexity to 15.
- JSCPD rejects clones of at least 8 lines and 50 tokens in production
  source. Test fixtures and cases repeat setup to stay readable on their
  own. Only source formats are scanned, so preset data and lock files are
  outside the clone check.
- Tracked source files may have at most 1,000 lines, including comments
  and blank lines.

## JavaScript

Use the Node.js version pinned in CI and install the locked tools with
`npm ci --prefix contrib/lint`. ESLint checks the recommended rules and
limits cyclomatic complexity to 10 and cognitive complexity to 15.
Use strict equality and avoid shadowing names or reassigning parameters.
Keep return values consistent. Prettier checks format through `make lint`
and applies it through `make format`.

`make lint-coverage` checks that each tracked C++, Python, and JavaScript
source file is selected by a linter.

## Comments and docstrings

Use names and structure to show what code does. Use comments to explain
rationale, invariants, or constraints the types cannot express. Omit step
narration and references to conversations, tasks, or review history.
Document important public interfaces with docstrings. Open with one complete
sentence describing the action. When documenting individual parameters and
return values, use the Sphinx fields `:param name:` and `:return:`.

## Documentation

- Start with what the reader needs to accomplish, then give context and steps.
  Limit the README to the project overview, scope, and entry points for
  readers.
- Keep a single authoritative source for rules and move notation in
  [docs/RULES.md](docs/RULES.md). Link to it from other pages without
  duplicating its content.
- Keep test results, commit SHAs, acceptance checklists, and development
  progress in PRs and CI. Keep work logs out of documentation.

## Commits and verification

Commit formatting-only changes, structural refactors, and behavior fixes
separately. For each batch, explain its purpose and report the checks run.
Run affected tests first during development. Run `make test` and `make lint`
before merging. Run a sanitizer build for changes to the rules core. Tests
should catch meaningful errors and protect behavior, contracts, or evidence.

Run `make coverage COVERAGE_BASE=origin/main` to measure coverage. On a PR,
at least 80% of changed coverable lines must run in each language. Total
coverage is reported without a minimum.
