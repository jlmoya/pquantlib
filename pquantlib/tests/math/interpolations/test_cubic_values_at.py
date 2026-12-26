"""The values of a cubic interpolation at many points at once are those one by one, to the last digit."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.math.interpolations.cubic_interpolation import CubicInterpolation, DerivativeApprox


@pytest.mark.parametrize("monotonic", [False, True])
@pytest.mark.parametrize("scheme", [DerivativeApprox.Spline, DerivativeApprox.Kruger])
def test_values_at_many_points(scheme: DerivativeApprox, monotonic: bool) -> None:
    rng = np.random.default_rng(3)
    xs = np.cumsum(rng.uniform(0.1, 1.0, 12))
    spline = CubicInterpolation(xs, rng.uniform(-2.0, 2.0, 12), scheme, monotonic)
    # inside, on the pillars and outside
    points = np.concatenate((rng.uniform(xs[0] - 1.0, xs[-1] + 1.0, 200), xs))
    one_by_one = [spline(x, allow_extrapolation=True) for x in points.tolist()]
    assert spline.at_points(points, allow_extrapolation=True).tolist() == one_by_one
