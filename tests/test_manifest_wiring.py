"""Every result-writing runner must record a provenance manifest.

Importing the runners pulls in torch/MuJoCo, so these tests inspect the source
instead: the alternative is a multi-minute simulation just to prove that one
call at the end of ``run`` is present.  The manifest module itself is covered
functionally in ``test_manifest.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "pss" / "eval" / "scripts"

RUNNERS = sorted(
    [
        "run_boundary_bench.py",
        "run_boundary_kde.py",
        "run_contact_coverage.py",
        "run_contact_event_runtime.py",
    ]
)


def _tree(filename: str) -> ast.Module:
    return ast.parse((SCRIPT_DIR / filename).read_text(encoding="utf-8"))


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


@pytest.mark.parametrize("filename", RUNNERS)
def test_runner_imports_write_manifest(filename):
    tree = _tree(filename)
    imported = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "pss.eval.manifest"
        and any(alias.name == "write_manifest" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert imported, f"{filename} must import write_manifest from pss.eval.manifest"


@pytest.mark.parametrize("filename", RUNNERS)
def test_runner_calls_write_manifest_with_provenance_fields(filename):
    calls = [
        node
        for node in ast.walk(_tree(filename))
        if isinstance(node, ast.Call) and _call_name(node) == "write_manifest"
    ]
    assert calls, f"{filename} never calls write_manifest"

    for call in calls:
        assert call.args, "write_manifest needs an output directory"
        keywords = {kw.arg for kw in call.keywords}
        assert {"seeds", "config", "inputs", "extra"} <= keywords, (
            f"{filename}: write_manifest is missing provenance fields "
            f"(got {sorted(keywords)})"
        )
