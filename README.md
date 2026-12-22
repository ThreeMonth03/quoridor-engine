# quoridor-engine

quoridor-engine is a Quoridor engine based on AlphaZero-style deep
reinforcement learning. It targets standard 9x9 two-player play and
includes two- and four-player games on boards from 3x3 through 9x9 in its
initial scope.

It currently provides a verified C++ rules core, a tuned alpha-beta engine,
a browser UI for playing against it, an arena for rating engines, and an
AlphaZero training loop whose 5x5 network beats the alpha-beta engine at
equal time ([docs/TRAINING.md](docs/TRAINING.md)).

## Quick start

You need a C++20 compiler, CMake 3.21 or newer, and Python 3.12 with
pybind11. From a fresh clone:

```sh
python3 -m venv .venv
.venv/bin/pip install pybind11
make build PYTHON=.venv/bin/python
.venv/bin/python -m quoridor.ui
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and select
**New game**. The default engine thinks for one second per move with up to
eight threads. See [docs/UI.md](docs/UI.md) for the controls.

## Repository layout

| Path | Purpose |
| --- | --- |
| `cpp/quoridor/rules/` | Board state, move generation, notation, and perft |
| `cpp/quoridor/search/` | Search and baseline players |
| `cpp/quoridor/nn/` | Neural-network encoding: action index, feature planes, symmetry |
| `cpp/quoridor/mcts/` | Batched PUCT search and the self-play game pool |
| `cpp/quoridor/qtp/` | Quoridor Text Protocol session |
| `cpp/quoridor/python/` | pybind11 wrappers |
| `cpp/binary/engine/` | QTP engine entry point |
| `cpp/binary/perft/` | Perft command-line entry point |
| `cpp/binary/pymod/` | Python extension entry point |
| `quoridor/` | Python package with the built C++ binding (`quoridor._core`) and QTP client (`quoridor.qtp`) |
| `quoridor/reference/` | Independent pure-Python rules and reference engine |
| `quoridor/ui/` | Local web UI server and static page |
| `quoridor/nn/` | PyTorch network, self-play training and NN engine |
| `quoridor/arena/` | Engine tournaments and ratings |
| `quoridor/arena/configs/` | Built-in arena configurations |
| `quoridor/nn/configs/` | Training run configurations |
| `contrib/ci/` | CI tools and Python requirements |
| `contrib/lint/` | C++ dependency checks |
| `contrib/benchmark/` | Throughput measurements |
| `contrib/external/` | Third-party engine adapters |
| `gtests/` | C++ tests named by domain |
| `tests/reference/` | Python reference rules tests |
| `tests/differential/` | C++ and Python rules comparison |
| `tests/qtp/` | QTP client and conformance tests |
| `tests/arena/` | Tournament and ratings tests |
| `tests/nn/` | Neural-network encoding, MCTS, training and engine tests |
| `tests/ui/` | Web UI server and page tests |
| `tests/external/` | Third-party adapter tests |
| `tests/contrib/` | Developer tooling tests |
| `docs/` | Rules, protocol, UI, arena, and training guides |

## Build and test

Install the locked Python tools for tests and CPU training on Linux x86_64
with Python 3.12.

```sh
.venv/bin/python -m pip install --require-hashes -r contrib/ci/requirements.txt
```

For GPU training, use a separate environment with your CUDA build of
PyTorch, NumPy, and pybind11. Build with that environment's Python.

Run `make build` to build, `make test` to run the tests, and `make asan` to
test with sanitizers. See [STYLE.md](STYLE.md) for `make lint` and `make tidy`.
The engine and perft executables are in `build/release/bin/`.

## Documentation

- Rules and move notation in [docs/RULES.md](docs/RULES.md)
- Text protocol and conformance checks in [docs/PROTOCOL.md](docs/PROTOCOL.md)
- Local web play in [docs/UI.md](docs/UI.md)
- Engine tournaments in [docs/ARENA.md](docs/ARENA.md)
- Neural-network encoding contract in [docs/NN.md](docs/NN.md)
- Training runs and results in [docs/TRAINING.md](docs/TRAINING.md)
- Development workflow in [CONTRIBUTING.md](CONTRIBUTING.md)
- Code and documentation conventions in [STYLE.md](STYLE.md)
- Agent coordination in [AGENTS.md](AGENTS.md)
