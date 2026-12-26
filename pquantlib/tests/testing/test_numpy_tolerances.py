"""Keep NumPy's implicit comparison tolerances out of every package's tests."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_LIMITS = {
    "numpy.allclose": ("rtol", "atol"),
    "numpy.isclose": ("rtol", "atol"),
    "numpy.testing.assert_allclose": ("rtol", "atol"),
    "numpy.testing.assert_almost_equal": ("decimal",),
    "numpy.testing.assert_array_almost_equal": ("decimal",),
    "numpy.testing.assert_approx_equal": ("significant",),
}


def _implicit_limits(source: str) -> list[str]:
    tree = ast.parse(source)
    imports: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imports[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    problems: list[str] = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        root, dot, rest = ast.unparse(call.func).partition(".")
        name = imports.get(root, root) + dot + rest
        if name not in _LIMITS:
            continue
        keywords = {kw.arg for kw in call.keywords}
        for index, limit in enumerate(_LIMITS[name], start=2):
            if len(call.args) <= index and limit not in keywords:
                problems.append(f"{call.lineno}: {name} missing {limit}")
    return problems


@pytest.mark.parametrize(
    ("source", "missing"),
    [
        ("import numpy as n; n.allclose(a, b, atol=0)", ["rtol"]),
        ("from numpy import isclose as near; near(a, b, 0)", ["atol"]),
        ("import numpy.testing as nt; nt.assert_allclose(a, b)", ["rtol", "atol"]),
        ("from numpy.testing import assert_allclose as check; check(a, b, rtol=0)", ["atol"]),
        ("from numpy import testing as t; t.assert_array_almost_equal(a, b)", ["decimal"]),
        ("import numpy; numpy.allclose(a, b, 0, 0)", []),
        ("from math import isclose; isclose(a, b)", []),
    ],
)
def test_comparison_imports(source: str, missing: list[str]) -> None:
    assert [problem.split()[-1] for problem in _implicit_limits(source)] == missing


def test_numpy_comparison_limits_are_explicit() -> None:
    root = Path(__file__).resolve().parents[3]
    problems: list[str] = []
    for path in sorted(root.glob("*/tests/**/*.py")):
        source = path.read_text(encoding="utf-8")
        if "numpy" in source and any(name.split(".")[-1] in source for name in _LIMITS):
            problems.extend(f"{path.relative_to(root)}:{issue}" for issue in _implicit_limits(source))
    assert not problems, "\n" + "\n".join(problems)
