"""Import allowlist check for the package and scripts (Requirement 19, criteria 7 and 11).

Every `.py` file under `src/looped_vs_stacked/` and `scripts/` is parsed with `ast`. Each
top-level imported name must be an allowed third-party library, the package itself or a
standard-library module. `torch.compile` is rejected both as `from torch import compile` and
as the attribute `torch.compile`.
"""

import ast
import sys
from pathlib import Path

ALLOWED_THIRD_PARTY = {"torch", "numpy", "pandas", "scipy", "matplotlib", "yaml", "tqdm"}
OWN_PACKAGE = "looped_vs_stacked"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _is_allowed(module: str) -> bool:
    top = module.split(".")[0]
    return top in ALLOWED_THIRD_PARTY or top == OWN_PACKAGE or top in sys.stdlib_module_names


def _violations(source: str, label: str) -> list[str]:
    tree = ast.parse(source, filename=label)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed(alias.name):
                    found.append(f"{label}:{node.lineno}: import of {alias.name} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            # level > 0 is a relative import, which stays inside the package.
            if node.level == 0 and not _is_allowed(node.module):
                found.append(f"{label}:{node.lineno}: import from {node.module} is not allowed")
            if node.level == 0 and node.module == "torch":
                for alias in node.names:
                    if alias.name == "compile":
                        found.append(f"{label}:{node.lineno}: from torch import compile")
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "compile"
            and isinstance(node.value, ast.Name)
            and node.value.id == "torch"
        ):
            found.append(f"{label}:{node.lineno}: torch.compile is not allowed")
    return found


def _scanned_files() -> list[Path]:
    return sorted((REPO_ROOT / "src" / OWN_PACKAGE).rglob("*.py")) + sorted(
        (REPO_ROOT / "scripts").glob("*.py")
    )


def test_imports_are_on_the_allowed_list() -> None:
    """Requirement 19, criteria 7 and 11: only allowed imports and no `torch.compile`."""
    files = _scanned_files()
    assert files, f"no Python files found under {REPO_ROOT / 'src' / OWN_PACKAGE}"
    violations = [
        line
        for path in files
        for line in _violations(
            path.read_text(encoding="utf-8"), path.relative_to(REPO_ROOT).as_posix()
        )
    ]
    assert violations == [], "\n".join(violations)


def test_scan_reports_rejected_imports() -> None:
    """Requirement 19, criterion 11: the scan names the file, line and rejected import."""
    source = (
        "import transformers\n"
        "from torch import compile\n"
        "import torch\n"
        "model = torch.compile(None)\n"
        "from . import sibling\n"
        "import collections.abc\n"
    )
    found = _violations(source, "probe.py")
    assert found == [
        "probe.py:1: import of transformers is not allowed",
        "probe.py:2: from torch import compile",
        "probe.py:4: torch.compile is not allowed",
    ], found
