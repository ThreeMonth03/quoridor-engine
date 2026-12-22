"""Check the direction of direct C++ includes between project layers."""

import argparse
import re
import sys
from pathlib import Path

# Paths are relative to cpp/. Each layer may also include its own headers.
_DEPENDENCIES = {
    "quoridor/rules": set(),
    "quoridor/nn": {"quoridor/rules"},
    "quoridor/mcts": {"quoridor/nn", "quoridor/rules"},
    "quoridor/search": {"quoridor/rules"},
    "quoridor/qtp": {"quoridor/rules", "quoridor/search"},
    "quoridor/python": {
        "quoridor/rules",
        "quoridor/search",
        "quoridor/nn",
        "quoridor/mcts",
    },
    "binary/engine": {"quoridor/qtp"},
    "binary/perft": {"quoridor/rules"},
    "binary/pymod": {"quoridor/python"},
}
_INCLUDE = re.compile(r'^\s*#\s*include\s*(?:<([^>]+)>|"([^"]+)")')


def _layer(cpp: Path, path: Path) -> str | None:
    if not path.is_relative_to(cpp):
        return None
    directory = "/".join(path.relative_to(cpp).parts[:2])
    return directory if directory in _DEPENDENCIES else None


def _included_layer(
    cpp: Path, source: Path, include: re.Match[str]
) -> str | None:
    angle, quoted = include.groups()
    if angle is not None:
        return _layer(cpp, (cpp / angle).resolve())
    local = source.parent / quoted
    if local.is_file() or quoted.startswith(("./", "../")):
        return _layer(cpp, local.resolve())
    return _layer(cpp, (cpp / quoted).resolve())


def check_layers(root: Path) -> list[str]:
    """Report invalid project includes in the C++ source tree."""
    root = root.resolve()
    cpp = root / "cpp"
    violations = []
    for source in sorted(cpp.rglob("*")):
        if source.suffix not in {".cpp", ".hpp", ".h", ".cc", ".ipp"}:
            continue
        relative = source.relative_to(root)
        layer = _layer(cpp, source)
        if layer is None:
            violations.append(f"{relative}:1: unmapped C++ layer")
            continue
        allowed = _DEPENDENCIES[layer] | {layer, None}
        for number, line in enumerate(
            source.read_text(encoding="ascii").splitlines(), 1
        ):
            include = _INCLUDE.match(line)
            if (
                include
                and _included_layer(cpp, source, include) not in allowed
            ):
                violations.append(
                    f"{relative}:{number}: {layer} cannot use {line.strip()}"
                )
    return violations


def main() -> int:
    """Print violations and return a failing status when any are found."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    violations = check_layers(parser.parse_args().root)
    for violation in violations:
        print(violation, file=sys.stderr)
    return int(bool(violations))


if __name__ == "__main__":
    sys.exit(main())
