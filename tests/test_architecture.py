"""Layer ordering (CLAUDE.md architecture).

L0 physics -> L1 models -> L2 sim -> L3 anomaly. A layer may import from a
lower layer, never from a higher one. Shortcutting across them is how an
environmental effect ends up as a game-level multiplier instead of entering
through a component model, which is the one design decision the project rests
on.
"""

import ast
from pathlib import Path

import pytest

from mlb_env_bot import LAYERS

SRC = Path(__file__).resolve().parents[1] / "src" / "mlb_env_bot"


def layer_of(module: str) -> int | None:
    """Layer index for a dotted module path, or None if it is not a layer."""
    parts = module.split(".")
    for part in parts:
        if part in LAYERS:
            return LAYERS[part]
    return None


def modules_in(layer_name: str) -> list[Path]:
    """Python files belonging to one layer package."""
    return sorted((SRC / layer_name).rglob("*.py"))


@pytest.mark.parametrize("layer_name", sorted(LAYERS))
def test_no_upward_imports(layer_name: str) -> None:
    """A layer never imports from a higher layer."""
    own_level = LAYERS[layer_name]
    offenders: list[str] = []

    for path in modules_in(layer_name):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            elif isinstance(node, ast.Import):
                names.extend(a.name for a in node.names)

            for name in names:
                if not name.startswith("mlb_env_bot"):
                    continue
                other = layer_of(name)
                if other is not None and other > own_level:
                    offenders.append(
                        f"{path.relative_to(SRC)} line {node.lineno}: "
                        f"L{own_level} {layer_name} imports L{other} ({name})"
                    )

    assert not offenders, "layer order violated:\n" + "\n".join(offenders)


def test_all_layers_exist() -> None:
    """Every declared layer has a package directory."""
    for name in LAYERS:
        assert (SRC / name / "__init__.py").exists(), f"missing layer package {name}"
