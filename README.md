# quoridor-engine

quoridor-engine is a Quoridor engine based on AlphaZero-style deep
reinforcement learning. It targets standard 9x9 two-player play and
includes two- and four-player games on boards from 3x3 through 9x9 in its
initial scope.

## Planned repository layout

| Path | Language | Purpose |
| --- | --- | --- |
| `cpp/quoridor/` | C++20 | Bitboard rules core, move generation, wall placement legality, and path checks |
| `quoridor/` | Python | pybind11 bindings, independent reference rules, training, and tools |
| `gtests/`, `tests/` | C++, Python | Unit tests, perft, and C++/Python differential tests |

## Build and test

Build and test instructions will arrive with the build system in [Issue #3](https://github.com/ThreeMonth03/quoridor-engine/issues/3).

## Documentation

- Rules and move notation in [docs/RULES.md](docs/RULES.md)
- Development workflow in [CONTRIBUTING.md](CONTRIBUTING.md)
- Code and documentation conventions in [STYLE.md](STYLE.md)
- Agent coordination in [AGENTS.md](AGENTS.md)
