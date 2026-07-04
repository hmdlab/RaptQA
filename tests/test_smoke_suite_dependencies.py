from __future__ import annotations

import ast
from pathlib import Path


def test_smoke_suite_avoids_legacy_imports() -> None:
    path = Path(__file__).resolve().parents[0] / "run_smoke_suite.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    legacy_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("selex_rbm.legacy"):
                    legacy_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.startswith("selex_rbm.legacy"):
                legacy_imports.append(module)
    assert not legacy_imports, f"run_smoke_suite imports legacy modules: {legacy_imports}"
