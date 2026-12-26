"""Many points or many pillars at once give the same digits as one after the other."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.cubic_interpolation import (
    BoundaryCondition,
    CubicInterpolation,
    CubicNaturalSpline,
    DerivativeApprox,
)
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.lagrange_interpolation import LagrangeInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_interpolation import LogLinearInterpolation

_X: Array = np.array([-1.0, -0.4, 0.1, 0.3, 1.7, 2.0])
_Y: Array = np.array([0.3, 0.1, 0.7, 0.7, 0.2, 1.1])


@pytest.mark.parametrize(
    "interpolation",
    [
        LinearInterpolation(_X, _Y),
        BackwardFlatInterpolation(_X, _Y),
        CubicNaturalSpline(_X, _Y),
        LogLinearInterpolation(_X, _Y),
        LagrangeInterpolation(_X, _Y),
    ],
    ids=lambda i: type(i).__name__,
)
def test_at_points_is_one_call_for_each_point(interpolation: Interpolation) -> None:
    points = np.concatenate((_X, np.linspace(-2.0, 3.0, 41)))
    expected = [interpolation(x, allow_extrapolation=True) for x in points.tolist()]
    assert interpolation.at_points(points, allow_extrapolation=True).tolist() == expected
    assert interpolation.at_points(_X).tolist() == [interpolation(x) for x in _X.tolist()]
    with pytest.raises(LibraryException, match="extrapolation at 3 not allowed"):
        interpolation.at_points(np.array([0.0, 3.0]))


def test_backward_flat_with_one_pillar_at_points() -> None:
    interpolation = BackwardFlatInterpolation(np.array([1.0]), np.array([0.4]))
    assert interpolation.at_points(np.array([0.0, 1.0, 2.0]), allow_extrapolation=True).tolist() == [0.4] * 3


@pytest.mark.parametrize("monotonic", [False, True])
@pytest.mark.parametrize("scheme", [DerivativeApprox.Spline, DerivativeApprox.Kruger, DerivativeApprox.Akima])
def test_many_pillars_have_the_coefficients_of_few(
    scheme: DerivativeApprox, monotonic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(42)
    x = np.sort(rng.uniform(-2.0, 3.0, 90))
    for y in (rng.normal(size=x.size), np.maximum(1.0 - np.exp(x), 0.0), np.round(rng.normal(size=x.size))):
        results: list[list[str]] = []
        for many_pillars in (10, 1000):
            monkeypatch.setattr("pquantlib.math.interpolations.cubic_interpolation._MANY_PILLARS", many_pillars)
            spline = CubicInterpolation(
                x, y, scheme, monotonic, BoundaryCondition.SecondDerivative, 0.1, BoundaryCondition.FirstDerivative, 0.2
            )
            # as text, because a flat stretch gives NaN with some schemes
            results.append(
                [
                    repr(numbers)
                    for numbers in (
                        spline.a_coefficients(),
                        spline.b_coefficients(),
                        spline.c_coefficients(),
                        spline.primitive_constants(),
                        spline.monotonicity_adjustments(),
                    )
                ]
            )
        assert results[0] == results[1]
