"""Check the text colours used on each theme surface."""

import re
from pathlib import Path

import pytest

_STYLESHEET = (
    Path(__file__).resolve().parents[2] / "quoridor/ui/static/style.css"
)
_SEATS = ("south", "west", "north", "east")
# Include inherited surfaces and the backgrounds of interactive states.
_BACKGROUNDS = {
    ":root": ("page", "panel", "selected"),
    'button, select, input[type="number"]': (
        "control",
        "control-hover",
        "panel",
        "selected",
    ),
    "button:disabled": ("control",),
    "button.primary": ("accent", "primary-hover"),
    "button.primary:disabled": ("control",),
    "option": ("control",),
    "::selection": ("accent",),
    ".panel-heading p, .panel-heading span": ("panel",),
    ".coordinate": ("panel",),
    ".pawn-initial": _SEATS,
    "#pass.suggested": ("control", "control-hover"),
    "#board-result": ("panel",),
    ".board-footer": ("panel",),
    ".turn h2": ("panel",),
    ".turn p, .seat-kind, .wall-count": ("panel", "selected"),
    ".seat-color": _SEATS,
    ".wall-count strong": ("panel", "selected"),
    "#probability-headline li": ("panel",),
    "#probability-change, #probability-detail": ("panel",),
    "#recommendation-change": ("panel",),
    "#probability-chart text": ("panel",),
    "#probability-chart .probability-label": ("panel",),
    "#probability-chart .probability-mark": ("panel",),
    ".analysis-panel dt": ("panel",),
    "#empty-record": ("panel",),
    ".move-number": ("panel", "selected"),
    ".move-mark": ("panel", "selected"),
    "#record li code": ("panel", "selected"),
    ".callout": ("error-bg",),
    "dialog": ("panel",),
    ".settings label, .seat-fields label": ("panel",),
    "#seat-settings legend": ("panel",),
}
_GRAPHIC_FILLS = {
    ".board-back",
    ".destination circle",
    ".destination rect",
    ".destination:focus-visible rect",
    ".move-hint",
    ".move-hint.played",
    ".pawn",
    ".pawn-ring",
    ".last-pawn-move",
    ".placed-wall",
    ".placed-wall.last-wall",
    ".preview",
    ".preview.legal",
    ".probability-line, .probability-leader",
    ".probability-point",
    ".probability-target",
    ".square",
    ".square.alt",
    ".wall-control",
    ".wall-target",
}


def _rules(css: str) -> list[tuple[str, dict[str, str]]]:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    blocks = re.findall(r"([^{}]+)\{([^{}]*)\}", css)
    return [
        (
            " ".join(selector.split()),
            dict(re.findall(r"([\w-]+)\s*:\s*([^;]+?)\s*(?:;|$)", body)),
        )
        for selector, body in blocks
    ]


def _tokens(value: str) -> tuple[str, ...]:
    match = re.fullmatch(r"var\(--([\w-]+)(?:, var\(--([\w-]+)\))?\)", value)
    assert match, f"Use a theme token for {value}"
    name, fallback = match.groups()
    if name == "seat":
        assert fallback is None or fallback in ("accent", "ink", "muted")
        return (*_SEATS, fallback) if fallback else _SEATS
    assert fallback is None
    return (name,)


def _luminance(value: str) -> float:
    assert re.fullmatch(r"#[0-9a-fA-F]{6}", value), value
    channels = [int(value[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        channel / 12.92
        if channel <= 0.04045
        else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return sum(
        weight * channel
        for weight, channel in zip(
            (0.2126, 0.7152, 0.0722), linear, strict=True
        )
    )


@pytest.mark.parametrize("appearance", ["light", "dark"])
def test_theme_text_contrast(appearance: str) -> None:
    rules = _rules(_STYLESHEET.read_text(encoding="utf-8"))
    themes = {
        properties["color-scheme"]: {
            key: value
            for key, value in properties.items()
            if key.startswith("--")
        }
        for selector, properties in rules
        if selector == ":root" and "color-scheme" in properties
    }
    assert themes["light"].keys() == themes["dark"].keys()
    theme = themes[appearance]
    checked = set()
    for selector, properties in rules:
        if "fill" in properties and selector not in _GRAPHIC_FILLS:
            assert properties["fill"] == "currentColor", selector
        if "color" not in properties:
            continue
        assert selector in _BACKGROUNDS, f"Missing text pairs for {selector}"
        backgrounds = _BACKGROUNDS[selector]
        background = properties.get(
            "background-color", properties.get("background")
        )
        if background:
            assert set(_tokens(background)) <= set(backgrounds), selector
        checked.add(selector)
        for ink in _tokens(properties["color"]):
            for surface in backgrounds:
                low, high = sorted(
                    (
                        _luminance(theme[f"--{ink}"]),
                        _luminance(theme[f"--{surface}"]),
                    )
                )
                ratio = (high + 0.05) / (low + 0.05)
                assert ratio >= 4.5, (
                    f"{appearance}: {selector}: --{ink} on --{surface} "
                    f"is {ratio:.2f}:1"
                )
    assert checked == _BACKGROUNDS.keys()
