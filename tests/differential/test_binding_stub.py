import ast
from pathlib import Path
from types import WrapperDescriptorType

import pytest

_core = pytest.importorskip(
    "quoridor._core", reason="quoridor._core is unavailable (run make build)"
)

_SPECIAL_MEMBERS = {"__init__", "__index__", "__int__", "__members__"}

# Pybind11 omits some types that the wrappers check at runtime.
_REFINED_TYPES = {
    "GameState.apply.notation": ("object", "str"),
    "SelfPlayPool.collect.features_out": ("object", "_FloatArray"),
    "SelfPlayPool.collect.mask_out": ("object", "_Mask"),
    "SelfPlayPool.submit.policy_logits": ("object", "_FloatArray"),
    "SelfPlayPool.submit.value_probs": ("object", "_FloatArray"),
    "SelfPlayPool.take_results.return": ("list", "list[_GameResult]"),
    "SelfPlayPool.take_samples.return": ("list", "list[_Sample]"),
    "encode_batch.states": ("list", "list[GameState]"),
    "encode_batch.features": ("object", "_FloatArray"),
    "encode_batch.legal_mask": ("object", "_Mask"),
    "mirror_features.features": ("ndarray", "_FloatArray"),
    "mirror_policy.policy": ("ndarray", "NDArray[DType]"),
    "mirror_policy.return": ("ndarray", "NDArray[DType]"),
    "mirror_value.value": ("ndarray", "NDArray[DType]"),
    "mirror_value.return": ("ndarray", "NDArray[DType]"),
    "parse_action.notation": ("object", "str"),
    "parse_square.notation": ("str", "str | bytes | bytearray"),
    "search.evaluator": ("Callable", "_Evaluator"),
    "search.stop": ("SearchStop", "SearchStop | None"),
    "search.on_progress": (
        "Callable | None",
        "Callable[[_SearchProgress], object] | None",
    ),
    "search.return": (
        "tuple",
        "tuple[str | None, NDArray[np.intc], _FloatArray, list[str]]",
    ),
}


def _annotation(node: ast.expr | None) -> str:
    if node is None:
        return ""
    name = (
        ast.unparse(node)
        .replace("quoridor._core.", "")
        .replace("collections.abc.", "")
        .replace("numpy.typing.", "")
        .replace("numpy.ndarray", "ndarray")
        .replace("numpy.", "np.")
        .replace("typing.", "")
    )
    if name == "NDArray[np.float32]":
        return "_FloatArray"
    if name == "NDArray[np.bool]":
        return "NDArray[np.bool_]"
    return name


def _check_type(label: str, native: ast.expr | None, stub: ast.expr | None):
    native_type = _annotation(native)
    stub_type = _annotation(stub)
    # The integer caster rejects Python floats, which satisfy SupportsInt.
    expected_type = native_type.replace("SupportsInt", "SupportsIndex")
    expected = _REFINED_TYPES.get(label, (native_type, expected_type))
    assert (native_type, stub_type) == expected, label


def _parameters(args: ast.arguments) -> list[ast.arg]:
    return [
        *args.posonlyargs,
        *args.args,
        *([args.vararg] if args.vararg else []),
        *args.kwonlyargs,
        *([args.kwarg] if args.kwarg else []),
    ]


def _check_signature(label: str, stub: ast.FunctionDef, runtime) -> None:
    is_property = any(
        isinstance(item, ast.Name) and item.id == "property"
        for item in stub.decorator_list
    )
    assert isinstance(runtime, property) == is_property, label
    function = runtime.fget if is_property else runtime
    assert callable(function), label
    # Pybind11 puts signatures in docstrings instead of inspect.signature().
    line = function.__doc__.splitlines()[0]
    native = ast.parse(f"def {stub.name}{line[line.index('(') :]}: ...").body[
        0
    ]
    assert isinstance(native, ast.FunctionDef)
    _check_type(f"{label}.return", native.returns, stub.returns)
    if is_property:
        assert ast.unparse(stub.args) == "self", label
        assert runtime.fset is None, label
        return

    native_args = _parameters(native.args)
    stub_args = _parameters(stub.args)
    assert len(native_args) == len(stub_args), label
    for actual, declared in zip(native_args, stub_args, strict=True):
        if declared.arg != "self" or "." not in label:
            _check_type(
                f"{label}.{declared.arg}",
                actual.annotation,
                declared.annotation,
            )
        actual.annotation = declared.annotation = None
    assert ast.unparse(native.args) == ast.unparse(stub.args), label


def _declarations(nodes: list[ast.stmt]) -> dict[str, ast.stmt]:
    declarations = {}
    for node in nodes:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            if not node.name.startswith("_") or node.name in _SPECIAL_MEMBERS:
                declarations[node.name] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(
            node.target, ast.Name
        ):
            declarations[node.target.id] = node
    return declarations


def _check_members(nodes: list[ast.stmt], scope, prefix: str = "") -> None:
    runtime = {
        name: value
        for name, value in vars(scope).items()
        if not name.startswith("_")
        or (
            name in _SPECIAL_MEMBERS
            and not isinstance(value, WrapperDescriptorType)
        )
    }
    stub = _declarations(nodes)
    assert stub.keys() == runtime.keys(), prefix or scope.__name__
    for name, node in stub.items():
        value = runtime[name]
        label = f"{prefix}{name}"
        if isinstance(node, ast.ClassDef):
            assert isinstance(value, type), label
            _check_members(node.body, value, f"{label}.")
        elif isinstance(node, ast.FunctionDef):
            _check_signature(label, node, value)
        else:
            expected = dict if name == "__members__" else scope
            assert isinstance(getattr(scope, name), expected), label


def test_binding_stub_matches_extension() -> None:
    path = Path(_core.__file__).with_name("_core.pyi")
    _check_members(ast.parse(path.read_text(encoding="utf-8")).body, _core)
