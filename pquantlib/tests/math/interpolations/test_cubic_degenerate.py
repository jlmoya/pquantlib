"""Cubic interpolation of flat data, equal slopes and repeated abscissas against C++.

Reference: ``migration-harness/cpp/probes/java/math/interpolations/cubic_degenerate_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.cubic_interpolation import (
    BoundaryCondition,
    CubicInterpolation,
    DerivativeApprox,
)
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load

_CASES: list[dict[str, Any]] = load("java/math/interpolations/cubic/degenerate")["cases"]


def _check(actual: Iterable[float], expected: list[float | None]) -> None:
    for a, e in zip(actual, expected, strict=True):
        if e is None:
            assert not math.isfinite(a)
        else:
            tolerance.tight(a, e)


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_matches_cpp(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    end = BoundaryCondition[inputs["end"]]

    def make() -> CubicInterpolation:
        return CubicInterpolation(
            np.array(inputs["x"]),
            np.array(inputs["y"]),
            DerivativeApprox[inputs["scheme"]],
            inputs["monotonic"],
            end,
            0.0,
            end,
            0.0,
        )

    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            make()
        assert str(refused.value) == expected
        return
    f = make()
    _check(f.a_coefficients(), expected["a"])
    _check(f.b_coefficients(), expected["b"])
    _check(f.c_coefficients(), expected["c"])
    assert f.monotonicity_adjustments() == expected["adjusted"]
    for x, *values in expected["values"]:
        _check((f(x), f.derivative(x), f.second_derivative(x), f.primitive(x)), values)
