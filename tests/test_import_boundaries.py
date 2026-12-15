"""core, episode and feedback must import no server, MCP or model SDK (brief section 10)."""

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parent.parent / "causalworld"
PURE_PACKAGES = ("core", "episode", "feedback")
ALLOWED_THIRD_PARTY = {"numpy", "pydantic", "networkx"}
FORBIDDEN_INTERNAL = ("causalworld.server", "causalworld.mcp", "causalworld.agents")


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import: resolve against the file's package
                parts = path.relative_to(PKG.parent).with_suffix("").parts[: -node.level]
                names.append(".".join([*parts, node.module or ""]).rstrip("."))
            elif node.module:
                names.append(node.module)
    return names


def _pure_files() -> list[Path]:
    return sorted(f for pkg in PURE_PACKAGES for f in (PKG / pkg).rglob("*.py"))


def test_pure_packages_exist() -> None:
    assert _pure_files(), "no files found in core/episode/feedback"


@pytest.mark.parametrize("path", _pure_files(), ids=lambda p: str(p.relative_to(PKG)))
def test_pure_package_imports(path: Path) -> None:
    import sys

    stdlib = sys.stdlib_module_names
    for name in _imports(path):
        top = name.split(".")[0]
        if top == "causalworld":
            assert not name.startswith(FORBIDDEN_INTERNAL), f"{path}: imports {name}"
        else:
            assert top in stdlib or top in ALLOWED_THIRD_PARTY, f"{path}: imports {name}"
