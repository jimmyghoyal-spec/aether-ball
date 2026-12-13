"""The physics purity contract (CLAUDE.md rule 4).

``physics/`` does no file I/O, no network, no config reads, and holds no global
mutable state. Enforced by walking the AST rather than by convention, because
convention does not survive a hurried afternoon.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.purity

PHYSICS_DIR = Path(__file__).resolve().parents[1] / "src" / "mlb_env_bot" / "physics"

BANNED_IMPORTS = {
    "os",
    "io",
    "pathlib",
    "socket",
    "requests",
    "httpx",
    "urllib",
    "urllib3",
    "json",
    "csv",
    "sqlite3",
    "duckdb",
    "pandas",
    "pyarrow",
    "yaml",
    "tomllib",
    "configparser",
    "pickle",
    "shelve",
    "subprocess",
    "shutil",
    "tempfile",
    "logging",
    "structlog",
    "random",
}

BANNED_CALLS = {"open", "print", "input", "eval", "exec", "compile", "globals"}

ALLOWED_FIRST_PARTY_PREFIX = "mlb_env_bot.physics"


def physics_files() -> list[Path]:
    """Every module in the physics package."""
    return sorted(PHYSICS_DIR.rglob("*.py"))


def test_physics_package_is_not_empty() -> None:
    """Guard against the suite passing because it found nothing to check."""
    assert physics_files(), "no modules found in physics/"


@pytest.mark.parametrize("path", physics_files(), ids=lambda p: p.name)
def test_no_banned_imports(path: Path) -> None:
    """No I/O, network, config, logging or randomness imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORTS:
                    offenders.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in BANNED_IMPORTS:
                offenders.append(f"line {node.lineno}: from {node.module} import ...")

    assert not offenders, f"{path.name} breaks physics purity:\n" + "\n".join(offenders)


@pytest.mark.parametrize("path", physics_files(), ids=lambda p: p.name)
def test_no_first_party_imports_outside_physics(path: Path) -> None:
    """physics/ imports nothing from the rest of the project.

    Importing config.py would be a config read by transitivity, and importing
    a model would invert the layer order.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("mlb_env_bot") and not node.module.startswith(
                ALLOWED_FIRST_PARTY_PREFIX
            ):
                offenders.append(f"line {node.lineno}: from {node.module}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("mlb_env_bot") and not alias.name.startswith(
                    ALLOWED_FIRST_PARTY_PREFIX
                ):
                    offenders.append(f"line {node.lineno}: import {alias.name}")

    assert not offenders, f"{path.name} imports outside physics/:\n" + "\n".join(offenders)


@pytest.mark.parametrize("path", physics_files(), ids=lambda p: p.name)
def test_no_banned_calls(path: Path) -> None:
    """No open(), print(), eval() and friends."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders = [
        f"line {node.lineno}: {node.func.id}()"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in BANNED_CALLS
    ]
    assert not offenders, f"{path.name} makes banned calls:\n" + "\n".join(offenders)


@pytest.mark.parametrize("path", physics_files(), ids=lambda p: p.name)
def test_no_mutable_module_state(path: Path) -> None:
    """No module-level mutable globals.

    A module-level list or dict is state that survives between calls, which
    makes a "pure" function's output depend on call history.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders: list[str] = []

    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            continue
        value = node.value
        if isinstance(value, (ast.List, ast.Dict, ast.Set)):
            offenders.append(f"line {node.lineno}: mutable module-level literal")
        elif (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id in {"list", "dict", "set", "defaultdict"}
        ):
            offenders.append(f"line {node.lineno}: mutable module-level {value.func.id}()")

    assert not offenders, f"{path.name} holds module state:\n" + "\n".join(offenders)


@pytest.mark.parametrize("path", physics_files(), ids=lambda p: p.name)
def test_every_public_function_is_documented(path: Path) -> None:
    """Every public function carries a docstring.

    In a module whose whole job is getting signs and units right, an
    undocumented signature is a latent bug.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders = [
        f"line {node.lineno}: {node.name}"
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
        and ast.get_docstring(node) is None
    ]
    assert not offenders, f"{path.name} has undocumented functions:\n" + "\n".join(offenders)
