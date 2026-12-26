"""Interpolations between points of which some have the same abscissa: C++ divides by zero and goes on.

Reference: ``migration-harness/cpp/probes/java/math/interpolations/equal_abscissas_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.backwardflat_linear_interpolation import BackwardflatLinearInterpolation
from pquantlib.math.interpolations.bilinear import BilinearInterpolation
from pquantlib.math.interpolations.convex_monotone_interpolation import ConvexMonotone
from pquantlib.math.interpolations.forward_flat import ForwardFlatInterpolation
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.lagrange_interpolation import LagrangeInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_interpolation import LogLinear
from pquantlib.math.interpolations.mixed_interpolation import MixedLinearCubicNaturalSpline
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load

_CASES: list[dict[str, Any]] = load("java/math/interpolations/equal/abscissas")["cases"]
_AT = (-0.5, 0.0, 0.4, 1.0, 1.7, 2.0, 2.3, 3.0, 3.6)
_KINDS: dict[str, Callable[[Array, Array], Interpolation]] = {
    "Linear": LinearInterpolation,
    "LogLinear": LogLinear().interpolate,
    "BackwardFlat": BackwardFlatInterpolation,
    "ForwardFlat": ForwardFlatInterpolation,
    "Lagrange": LagrangeInterpolation,
    "ConvexMonotone": ConvexMonotone().interpolate,
    "MixedLinearCubic": lambda x, y: MixedLinearCubicNaturalSpline(x, y, 1),
}


def _check(actual: float, expected: float | None) -> None:
    if expected is None:
        assert not math.isfinite(actual)
    else:
        tolerance.tight(actual, expected)


@pytest.mark.parametrize("case", [c for c in _CASES if "x" in c["inputs"]], ids=lambda c: c["name"])
def test_matches_cpp(case: dict[str, Any]) -> None:
    kind, expected = case["inputs"]["kind"], case["expected"]
    x, y = np.array(case["inputs"]["x"]), np.array(case["inputs"]["y"])
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            _KINDS[kind](x, y)
        assert str(refused.value) == expected
        return
    f = _KINDS[kind](x, y)
    for at, row in zip(_AT, expected, strict=True):
        actual = [f(at, allow_extrapolation=True)]
        if kind not in ("Lagrange", "ConvexMonotone"):
            actual.append(f.derivative(at, allow_extrapolation=True))
        if kind not in ("Lagrange", "LogLinear"):
            actual.append(f.primitive(at, allow_extrapolation=True))
        for a, e in zip(actual, row, strict=True):
            _check(a, e)


@pytest.mark.parametrize(
    ("name", "kind"),
    [("2D Bilinear", BilinearInterpolation), ("2D BackwardflatLinear", BackwardflatLinearInterpolation)],
)
def test_two_dimensions_match_cpp(
    name: str, kind: type[BilinearInterpolation] | type[BackwardflatLinearInterpolation]
) -> None:
    across, down = np.array([0.0, 1.0, 1.0, 2.0]), np.array([0.0, 0.0, 1.0])
    z = np.array([[1.0 + i * i + 0.3 * (j * j) for j in range(4)] for i in range(3)])
    f = kind(across, down, z)
    for x, y, expected in next(c["expected"] for c in _CASES if c["name"] == name):
        _check(f(x, y, allow_extrapolation=True), expected)
