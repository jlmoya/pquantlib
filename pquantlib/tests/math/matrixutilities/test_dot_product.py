"""The dot product and the solvers built on it, on vectors long enough for the order of the sum to show.

Probe source: migration-harness/cpp/probes/v143_math_dotproduct/probe.cpp
Reference:    migration-harness/references/v143/math/dotproduct.json
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pquantlib.math.array import Array, dot_product, norm2
from pquantlib.math.matrixutilities.bicgstab import BiCGstab
from pquantlib.math.matrixutilities.gmres import GMRES
from pquantlib.math.matrixutilities.householder import HouseholderReflection, HouseholderTransformation
from pquantlib.testing import reference_reader, tolerance

_REF: dict[str, Any] = reference_reader.load("v143/math/dotproduct")
_VECTORS: dict[int, dict[str, Any]] = {c["n"]: c for c in _REF["products"]}


def _apply(x: Array) -> Array:
    """The matrix of the probe."""
    n = x.shape[0]
    y = (4.0 + np.array([math.sin(float(i)) for i in range(n)])) * x
    y[1:] += -1.3 * x[:-1]
    y[:-1] += -0.9 * x[1:]
    y[7:] += 0.05 * x[:-7]
    y[:-7] += 0.05 * x[7:]
    return y


def _first(n: int) -> Array:
    return np.array([math.sin(1.7 * i + 0.3) / (i + 1.0) for i in range(n)])


def _second(n: int) -> Array:
    return np.array([math.cos(0.9 * i) * (i % 7 + 1.0) for i in range(n)])


@pytest.mark.parametrize("n", _VECTORS)
def test_sums_run_from_the_first_element_to_the_last(n: int) -> None:
    case = _VECTORS[n]
    a = np.array(case["a"])
    b = np.array(case["b"])
    tolerance.exact(dot_product(a, b), case["dot"])
    tolerance.exact(norm2(a), case["norm_a"])
    tolerance.exact(norm2(b), case["norm_b"])


@pytest.mark.parametrize("case", _REF["solvers"], ids=lambda c: f"n={c['n']}")
def test_solvers_match_cpp(case: dict[str, Any]) -> None:
    n = case["n"]
    b = _second(n)
    bicgstab = BiCGstab(_apply, 200, 1.0e-8).solve(b)
    assert bicgstab.iterations == case["bicgstab_iterations"]
    gmres = GMRES(_apply, 100, 1.0e-8).solve(b)
    unit = np.zeros(n)
    unit[0] = 1.0
    # The residuals are small differences of large numbers, so a last bit anywhere shows in them.
    for name, actual in (
        ("bicgstab_error", [bicgstab.error]),
        ("bicgstab", bicgstab.x),
        ("gmres_errors", gmres.errors),
        ("gmres", gmres.x),
        ("reflected", HouseholderReflection(unit)(b)),
        ("transformed", HouseholderTransformation(_first(n))(b)),
    ):
        expected = np.atleast_1d(case[name])
        assert len(actual) == len(expected)
        for i, (x, e) in enumerate(zip(actual, expected, strict=True)):
            tolerance.exact(float(x), float(e), reason=f"{name}[{i}]")
