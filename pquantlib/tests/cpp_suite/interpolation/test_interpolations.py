"""Interpolations in one and more dimensions, and Richardson extrapolation.

# C++ parity: test-suite/interpolations.cpp (v1.44.1).

``testAkimaWithFewPoints`` is in ``tests/math/interpolations/test_akima_cubic_interpolation.py``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.experimental.math.laplace_interpolation import LaplaceInterpolation, laplace_interpolation
from pquantlib.experimental.volatility.no_arb_sabr import (
    BETA_MAX,
    BETA_MIN,
    NU_MAX,
    NU_MIN,
    RHO_MAX,
    RHO_MIN,
    SIGMA_I_MAX,
    SIGMA_I_MIN,
)
from pquantlib.experimental.volatility.no_arb_sabr_interpolation import NoArbSabrInterpolation, NoArbSabrSpecs
from pquantlib.experimental.volatility.no_arb_sabr_smile_section import NoArbSabrSmileSection
from pquantlib.math.array import Array
from pquantlib.math.bspline import BSpline
from pquantlib.math.closeness import close, close_enough
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.integrals.simpson import SimpsonIntegral
from pquantlib.math.interpolations.backward_flat import BackwardFlat, BackwardFlatInterpolation
from pquantlib.math.interpolations.bicubic_spline import BicubicSpline
from pquantlib.math.interpolations.chebyshev_interpolation import (
    ChebyshevInterpolation,
    PointsType,
    chebyshev_nodes_canonical,
)
from pquantlib.math.interpolations.cubic_interpolation import (
    BoundaryCondition,
    CubicInterpolation,
    CubicNaturalSpline,
    DerivativeApprox,
    FritschButlandCubic,
)
from pquantlib.math.interpolations.flat_extrapolation import FlatExtrapolator
from pquantlib.math.interpolations.forward_flat import ForwardFlatInterpolation
from pquantlib.math.interpolations.interpolation import Interpolation, interpolate_without_update
from pquantlib.math.interpolations.kernel_interpolation import KernelInterpolation
from pquantlib.math.interpolations.kernel_interpolation_2d import KernelInterpolation2D
from pquantlib.math.interpolations.lagrange_interpolation import LagrangeInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.mixed_interpolation import (
    MixedInterpolation,
    MixedLinearCubicInterpolation,
    MixedLinearCubicNaturalSpline,
)
from pquantlib.math.interpolations.multi_cubic_spline import MultiCubicSpline
from pquantlib.math.interpolations.sabr_formula import (
    sabr_floch_kennedy_volatility,
    sabr_guess,
    sabr_volatility,
    shifted_sabr_volatility,
    validate_sabr_parameters,
)
from pquantlib.math.interpolations.sabr_interpolation import SABRInterpolation, SABRSpecs
from pquantlib.math.kernel_functions import GaussianKernel
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.math.randomnumbers.halton import HaltonRsg
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg
from pquantlib.math.richardson_extrapolation import RichardsonExtrapolation
from pquantlib.termstructures.volatility.volatility_type import VolatilityType

_NOT_A_KNOT = (BoundaryCondition.NotAKnot, 0.0)


def _x_range(start: float, finish: float, points: int) -> Array:
    dx = (finish - start) / (points - 1)
    return np.array([*(start + i * dx for i in range(points - 1)), finish])


def _gaussian(x: Array) -> Array:
    return np.array([math.exp(-a * a) for a in x.tolist()])


def _parabolic(x: Array) -> Array:
    return -x * x


def _spline(
    x: Array,
    y: Array,
    left: tuple[BoundaryCondition, float],
    right: tuple[BoundaryCondition, float] | None = None,
    *,
    monotonic: bool,
) -> CubicInterpolation:
    """A spline whose two ends have the same condition unless another one is given for the right end."""
    return CubicInterpolation(x, y, DerivativeApprox.Spline, monotonic, *left, *(right or left))


def _wrong_values(tag: str, cubic: Interpolation, x: Array, y: Array) -> list[str]:
    return [
        f"{tag} at {a}: {cubic(a)} instead of {b}"
        for a, b in zip(x.tolist(), y.tolist(), strict=True)
        if not abs(cubic(a) - b) <= 2.0e-15
    ]


def _wrong_slope(tag: str, cubic: Interpolation, x: float, value: float) -> list[str]:
    slope = cubic.derivative(x)
    return [] if abs(slope - value) <= 1.0e-14 else [f"{tag}, first derivative at {x}: {slope} instead of {value}"]


def _wrong_curvature(tag: str, cubic: Interpolation, x: float, value: float) -> list[str]:
    curvature = cubic.second_derivative(x)
    if abs(curvature - value) <= 1.0e-13:
        return []
    return [f"{tag}, second derivative at {x}: {curvature} instead of {value}"]


def _wrong_not_a_knot(tag: str, cubic: CubicInterpolation) -> list[str]:
    """The first two polynomials have the same cubic coefficient, and so have the last two."""
    c = cubic.c_coefficients()
    return [
        f"{tag}: cubic coefficients {a} and {b}"
        for a, b in ((c[0], c[1]), (c[-2], c[-1]))
        if not abs(a - b) <= 1.0e-14
    ]


def _asymmetries(tag: str, cubic: Interpolation, x_min: float) -> list[str]:
    failures: list[str] = []
    x = x_min
    while x < 0.0:
        if not abs(cubic(x) - cubic(-x)) <= 1.0e-15:
            failures.append(f"{tag} at {x}: {cubic(x)} and {cubic(-x)}")
        x += 0.1
    return failures


def _close_in_percent(x: float, y: float, tolerance: float) -> bool:
    """``QL_CHECK_CLOSE``."""
    return abs(x - y) <= 0.01 * tolerance * min(abs(x), abs(y))


class _UpdateCounter(Interpolation):
    """An interpolation whose value is the number of its updates."""

    def __init__(self, x_seq: Array, y_seq: Array, update: bool = True) -> None:
        super().__init__(x_seq, y_seq)
        self._update_calls = 0
        if update:
            self.update()

    def update(self) -> None:
        self._update_calls += 1

    def _value(self, x: float) -> float:
        return self._update_calls


class _OldFactory:
    def interpolate(self, x_seq: Array, y_seq: Array) -> Interpolation:
        return _UpdateCounter(x_seq, y_seq)


class _NewFactory:
    def interpolate(self, x_seq: Array, y_seq: Array, update: bool = True) -> Interpolation:
        return _UpdateCounter(x_seq, y_seq, update)


def test_interpolate_without_update() -> None:
    """A factory without the argument ``update`` calculates at once, one with it when it is asked to."""
    x = _x_range(-2.0, 2.0, 4)
    y = _parabolic(x)
    for factory, updates in ((_OldFactory(), 1), (_NewFactory(), 0)):
        interpolation = interpolate_without_update(factory, x, y)
        assert interpolation(0.0) == updates
        interpolation.update()
        assert interpolation(0.0) == updates + 1


def test_spline_error_on_gaussian_values() -> None:
    """The errors of the 1983 paper of Hyman, "Accurate monotonicity preserving cubic interpolation".

    With the improved filter of the 1989 paper of Dougherty, Edelman and Hyman the monotonic spline through 17
    points is not filtered any more, so its error is the one of the other spline.
    """
    # points, error of the complete spline and tolerance, error of the monotonic one and tolerance
    cases = (
        (5, 3.5e-2, 0.1e-2, 1.7e-2, 0.1e-2),
        (9, 2.0e-3, 0.1e-3, 2.0e-3, 0.1e-3),
        (17, 4.0e-5, 0.1e-5, 4.0e-5, 0.1e-5),
        (33, 1.8e-6, 0.1e-6, 1.8e-6, 0.1e-6),
    )
    integral = SimpsonIntegral(1e-12, 10000)
    # not explained, but needed for the numbers of the paper
    scale_factor = 1.9

    failures: list[str] = []
    for n, error, tolerance, monotonic_error, monotonic_tolerance in cases:
        x = _x_range(-1.7, 1.9, n)
        y = _gaussian(x)
        for monotonic, expected, limit in (
            (False, error, tolerance),
            (True, monotonic_error, monotonic_tolerance),
        ):
            f = _spline(x, y, _NOT_A_KNOT, monotonic=monotonic)

            def squared_error(t: float, f: Interpolation = f) -> float:
                difference = f(t) - math.exp(-t * t)
                return difference * difference

            result = math.sqrt(integral(squared_error, -1.7, 1.9)) / scale_factor
            if not abs(result - expected) <= limit:
                failures.append(f"{n} points, {monotonic=}: {result} instead of {expected}")
    assert not failures, "\n".join(failures)


def test_spline_on_gaussian_values() -> None:
    """The spline goes below zero near the ends, the monotonic one does not."""
    x1_bad, x2_bad = -1.7, 1.7
    failures: list[str] = []
    start = -1.9
    for _ in range(2):
        x = _x_range(start, start + 3.6, 5)
        y = _gaussian(x)

        f = _spline(x, y, _NOT_A_KNOT, monotonic=False)
        failures += _wrong_values("not-a-knot spline", f, x, y)
        failures += _wrong_not_a_knot("not-a-knot spline", f)
        if f(x1_bad) > 0.0 and f(x2_bad) > 0.0:
            failures.append(f"bad performance unverified: {f(x1_bad)}, {f(x2_bad)}")

        f = _spline(x, y, _NOT_A_KNOT, monotonic=True)
        failures += _wrong_values("MC not-a-knot spline", f, x, y)
        failures += [f"MC not-a-knot spline at {a}: {f(a)}" for a in (x1_bad, x2_bad) if not f(a) >= 0.0]
        start += 0.2
    assert not failures, "\n".join(failures)


def test_spline_on_rpn15a_values() -> None:
    """The splines overshoot at 11, the monotonic ones do not."""
    x = np.array([7.99, 8.09, 8.19, 8.7, 9.2, 10.0, 12.0, 15.0, 20.0])
    y = np.array([0.0, 2.76429e-5, 4.37498e-5, 0.169183, 0.469428, 0.943740, 0.998636, 0.999919, 0.999994])
    ends = (7.99, 20.0)
    x_bad = 11.0
    natural = (BoundaryCondition.SecondDerivative, 0.0)
    clamped = (BoundaryCondition.FirstDerivative, 0.0)
    failures: list[str] = []

    f = _spline(x, y, natural, monotonic=False)
    failures += _wrong_values("natural spline", f, x, y)
    for end in ends:
        failures += _wrong_curvature("natural spline", f, end, 0.0)
    if not f(x_bad) >= 1.0:
        failures.append(f"natural spline: poor performance unverified, {f(x_bad)}")

    f = _spline(x, y, clamped, monotonic=False)
    failures += _wrong_values("clamped spline", f, x, y)
    for end in ends:
        failures += _wrong_slope("clamped spline", f, end, 0.0)
    if not f(x_bad) >= 1.0:
        failures.append(f"clamped spline: poor performance unverified, {f(x_bad)}")

    f = _spline(x, y, _NOT_A_KNOT, monotonic=False)
    failures += _wrong_values("not-a-knot spline", f, x, y)
    failures += _wrong_not_a_knot("not-a-knot spline", f)
    if not f(x_bad) >= 1.0:
        failures.append(f"not-a-knot spline: poor performance unverified, {f(x_bad)}")

    f = _spline(x, y, natural, monotonic=True)
    failures += _wrong_values("MC natural spline", f, x, y)
    if not f(x_bad) <= 1.0:
        failures.append(f"MC natural spline: good performance unverified, {f(x_bad)}")

    f = _spline(x, y, clamped, monotonic=True)
    failures += _wrong_values("MC clamped spline", f, x, y)
    for end in ends:
        failures += _wrong_slope("MC clamped spline", f, end, 0.0)
    if not f(x_bad) <= 1.0:
        failures.append(f"MC clamped spline: good performance unverified, {f(x_bad)}")

    f = _spline(x, y, _NOT_A_KNOT, monotonic=True)
    failures += _wrong_values("MC not-a-knot spline", f, x, y)
    if not f(x_bad) <= 1.0:
        failures.append(f"MC not-a-knot spline: good performance unverified, {f(x_bad)}")

    assert not failures, "\n".join(failures)


def test_spline_on_generic_values() -> None:
    """Blossey, Frigyik and Farnum, "A Note On CubicSpline Splines"."""
    x = np.array([0.0, 1.0, 3.0, 4.0])
    y = np.array([0.0, 0.0, 2.0, 2.0])
    natural_y2 = (0.0, 1.5, -1.5, 0.0)
    second = BoundaryCondition.SecondDerivative
    failures: list[str] = []

    natural = _spline(x, y, (second, natural_y2[0]), (second, natural_y2[-1]), monotonic=False)
    failures += _wrong_values("natural spline", natural, x, y)
    for a, expected in zip(x.tolist(), natural_y2, strict=True):
        if not abs(natural.second_derivative(a) - expected) <= 3e-16:
            failures.append(
                f"natural spline, second derivative at {a}: {natural.second_derivative(a)} instead of {expected}"
            )

    clamped = _spline(x, y, (BoundaryCondition.FirstDerivative, 0.0), monotonic=False)
    failures += _wrong_values("clamped spline", clamped, x, y)
    failures += _wrong_slope("clamped spline", clamped, 0.0, 0.0)
    failures += _wrong_slope("clamped spline", clamped, 4.0, 0.0)

    not_a_knot = _spline(x, y, _NOT_A_KNOT, monotonic=False)
    failures += _wrong_values("not-a-knot spline", not_a_knot, x, y)
    failures += _wrong_not_a_knot("not-a-knot spline", not_a_knot)

    if not clamped(3.5) <= natural(3.5) <= not_a_knot(3.5):
        failures.append(f"not in increasing order at 3.5: {clamped(3.5)}, {natural(3.5)}, {not_a_knot(3.5)}")
    assert not failures, "\n".join(failures)


def test_simmetric_end_conditions() -> None:
    x = _x_range(-1.8, 1.8, 9)
    y = _gaussian(x)

    f = _spline(x, y, _NOT_A_KNOT, monotonic=False)
    failures = _wrong_values("not-a-knot spline", f, x, y)
    failures += _wrong_not_a_knot("not-a-knot spline", f)
    failures += _asymmetries("not-a-knot spline", f, float(x[0]))

    f = _spline(x, y, _NOT_A_KNOT, monotonic=True)
    failures += _wrong_values("MC not-a-knot spline", f, x, y)
    failures += _asymmetries("MC not-a-knot spline", f, float(x[0]))
    assert not failures, "\n".join(failures)


_PARABOLA_ENDS = (
    ("not-a-knot", _NOT_A_KNOT, _NOT_A_KNOT),
    ("clamped", (BoundaryCondition.FirstDerivative, 4.0), (BoundaryCondition.FirstDerivative, -4.0)),
    ("second derivative", (BoundaryCondition.SecondDerivative, -2.0), (BoundaryCondition.SecondDerivative, -2.0)),
)


def test_derivative_end_conditions() -> None:
    """Every end condition gives the parabola with its slopes 4 and -4 and its second derivative -2."""
    x = _x_range(-2.0, 2.0, 4)
    y = _parabolic(x)
    failures: list[str] = []
    for monotonic, (name, left, right) in itertools.product((False, True), _PARABOLA_ENDS):
        tag = f"{name}, {monotonic=}"
        f = _spline(x, y, left, right, monotonic=monotonic)
        failures += _wrong_values(tag, f, x, y)
        failures += _wrong_slope(tag, f, float(x[0]), 4.0)
        failures += _wrong_slope(tag, f, float(x[-1]), -4.0)
        failures += _wrong_curvature(tag, f, float(x[0]), -2.0)
        failures += _wrong_curvature(tag, f, float(x[-1]), -2.0)
    assert not failures, "\n".join(failures)


def test_non_restrictive_hyman_filter() -> None:
    """The monotonic splines reach the top of the parabola, which is between two points.

    R. L. Dougherty, A. Edelman and J. M. Hyman, "Nonnegativity-, Monotonicity-, or Convexity-Preserving
    CubicSpline and Quintic Hermite Interpolation", 1989.
    """
    x = _x_range(-2.0, 2.0, 4)
    y = _parabolic(x)
    top = {name: _spline(x, y, left, right, monotonic=True)(0.0) for name, left, right in _PARABOLA_ENDS}
    assert all(abs(value) <= 1e-15 for value in top.values()), top


def _multif(s: float, t: float, u: float, v: float, w: float) -> float:
    return math.sqrt(
        s * math.sinh(math.log(t)) + math.exp(math.sin(u) * math.sin(3 * v)) + math.sinh(math.log(v * w))
    )


def test_multi_spline() -> None:
    dimensions = (6, 5, 5, 6, 4)
    offsets = (1.005, 14.0, 33.005, 35.025, 19.025)
    r = 0.15
    grid = [list(itertools.accumulate([r] * (n - 1), initial=x)) for n, x in zip(dimensions, offsets, strict=True)]
    y5 = np.array([_multif(*point) for point in itertools.product(*grid)]).reshape(dimensions)
    spline = MultiCubicSpline(grid, y5)

    failures: list[str] = []
    # it would fail at the first and the last point of an axis
    for index in itertools.product(*(range(1, n - 1) for n in dimensions)):
        point = [axis[i] for axis, i in zip(grid, index, strict=True)]
        if not abs(spline(point) - y5[index]) <= 1e-16:
            failures.append(f"at {point}: {spline(point)} instead of {y5[index]}")

    rsg = SobolRsg(5, 42)
    # C++ tried up to 2^21-1 draws
    for _ in range(1023):
        draw = rsg.next_sequence().tolist()
        point = [axis[0] + z * (axis[-1] - axis[0]) for axis, z in zip(grid, draw, strict=True)]
        interpolated, expected = spline(point), _multif(*point)
        if not abs(interpolated - expected) <= 1.7e-4:
            failures.append(f"at {point}: {interpolated} instead of {expected}")
    assert not failures, "\n".join(failures)


def test_as_functor() -> None:
    f = LinearInterpolation(np.array([0.0, 1.0, 2.0, 3.0, 4.0]), np.array([5.0, 4.0, 3.0, 2.0, 1.0]))
    x2 = (-2.0, -1.0, 0.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0)

    with pytest.raises(LibraryException):
        list(map(f, x2))

    f.enable_extrapolation()
    y2 = list(map(f, x2))
    failures = [
        f"at {x}: {y} instead of {5.0 - x}" for x, y in zip(x2, y2, strict=True) if not abs(y - (5.0 - x)) <= 1.0e-12
    ]
    assert not failures, "\n".join(failures)


def _sign(y1: float, y2: float) -> int:
    return 0 if y1 == y2 else 1 if y1 < y2 else -1


def test_fritsch_butland() -> None:
    """Between two points the interpolation is monotonic."""
    x = (0.0, 1.0, 2.0, 3.0, 4.0)
    cases = ((1.0, 2.0, 1.0, 1.0, 2.0), (1.0, 2.0, 1.0, 1.0, 1.0), (2.0, 1.0, 0.0, 2.0, 3.0))
    failures: list[str] = []
    for i, y in enumerate(cases):
        f = FritschButlandCubic(np.array(x), np.array(y))
        for j in range(4):
            expected = _sign(y[j], y[j + 1])
            for k in range(10):
                x1, x2 = x[j] + k * 0.1, x[j] + (k + 1) * 0.1
                y1, y2 = f(x1), f(x2)
                if math.isnan(y1):
                    failures.append(f"case {i}: f({x1}) = {y1}")
                elif _sign(y1, y2) != expected:
                    failures.append(f"case {i} is not monotonic: f({x1}) = {y1}, f({x2}) = {y2}")
    assert not failures, "\n".join(failures)


def _flat_failures(f: Interpolation, x: Sequence[float], y: Sequence[float], levels: Sequence[float]) -> list[str]:
    """The checks of a piecewise constant interpolation, whose value within the intervals is ``levels``."""
    failures: list[str] = []

    def check(tag: str, p: float, calculated: float, expected: float) -> None:
        if not abs(calculated - expected) <= 1.0e-12:
            failures.append(f"{tag} at {p}: {calculated} instead of {expected}")

    middles = [(a + b) / 2 for a, b in itertools.pairwise(x)]
    for p, expected in zip(x, y, strict=True):
        check("value", p, f(p), expected)
    for p, expected in zip(middles, levels, strict=True):
        check("value", p, f(p), expected)

    f.enable_extrapolation()
    for p, expected in ((x[0] - 0.5, y[0]), (x[-1] + 0.5, y[-1])):
        check("extrapolation", p, f(p), expected)

    check("primitive", x[0], f.primitive(x[0]), 0.0)
    area = 0.0
    for (a, b), level in zip(itertools.pairwise(x), levels, strict=True):
        area += (b - a) * level
        check("primitive", b, f.primitive(b), area)

    area = 0.0
    for (a, b), p, level in zip(itertools.pairwise(x), middles, levels, strict=True):
        area += (b - a) * level / 2
        check("primitive", p, f.primitive(p), area)
        area += (b - a) * level / 2
    return failures


def test_backward_flat() -> None:
    x = (0.0, 1.0, 2.0, 3.0, 4.0)
    y = (5.0, 4.0, 3.0, 2.0, 1.0)
    failures = _flat_failures(BackwardFlatInterpolation(np.array(x), np.array(y)), x, y, y[1:])
    assert not failures, "\n".join(failures)


def test_forward_flat() -> None:
    x = (0.0, 1.0, 2.0, 3.0, 4.0)
    y = (5.0, 4.0, 3.0, 2.0, 1.0)
    failures = _flat_failures(ForwardFlatInterpolation(np.array(x), np.array(y)), x, y, y[:-1])
    assert not failures, "\n".join(failures)


def test_mixed_linear_cubic_match_derivatives() -> None:
    k = 2
    x = _x_range(-2.0, 2.0, 6)
    f = MixedLinearCubicInterpolation(
        x,
        _parabolic(x),
        k,
        MixedInterpolation.Behavior.SplitRanges,
        DerivativeApprox.Spline,
        False,
        BoundaryCondition.FirstDerivative,
        None,
        BoundaryCondition.SecondDerivative,
        0.0,
    )
    tolerance = 1.0e-12
    eps = tolerance / 10
    x_switch = float(x[k])
    assert abs(f.derivative(x_switch - eps) - f.derivative(x_switch + eps)) <= tolerance


def test_mixed_linear_cubic_switch_point() -> None:
    """The switch point is one of the points; if it is the last one the points are still reproduced."""
    n = 5
    x = _x_range(-2.0, 2.0, n)
    y = _parabolic(x)
    with pytest.raises(LibraryException, match="n is too large"):
        MixedLinearCubicNaturalSpline(x, y, n)

    f = MixedLinearCubicNaturalSpline(x, y, n - 1)
    interpolated = [f(a) for a in x.tolist()]
    assert all(abs(a - b) <= 1e-12 for a, b in zip(interpolated, y.tolist(), strict=True)), interpolated


_SABR_STRIKES = (
    *(0.03, 0.032, 0.034, 0.036, 0.038, 0.04, 0.042, 0.044, 0.046, 0.048, 0.05, 0.052, 0.054, 0.056, 0.058),
    *(0.06, 0.062, 0.064, 0.066, 0.068, 0.07, 0.072, 0.074, 0.076, 0.078, 0.08, 0.082, 0.084, 0.086, 0.088),
    0.09,
)


class _Sabr(NamedTuple):
    alpha: float
    beta: float
    nu: float
    rho: float


def _start(initial: _Sabr, guess: _Sabr, fixed: Sequence[bool]) -> _Sabr:
    """The parameters of ``initial`` that are fixed, and the others of ``guess``."""
    return _Sabr(*(a if is_fixed else b for a, b, is_fixed in zip(initial, guess, fixed, strict=True)))


def _parameter_errors(fit: SABRInterpolation | NoArbSabrInterpolation, expected: _Sabr, limit: float) -> list[str]:
    calibrated = _Sabr(fit.alpha(), fit.beta(), fit.nu(), fit.rho())
    return [
        f"{name} {value} instead of {goal}"
        for name, value, goal in zip(_Sabr._fields, calibrated, expected, strict=True)
        if not abs(value - goal) <= limit
    ]


def test_sabr_interpolation() -> None:
    """Fits with every choice of fixed parameters find the parameters of the volatilities again.

    The limit for the error of a fit is lower than usual: some of them end in a local minimum with the first guess,
    and only then others are tried.
    """
    volatilities = (
        *(1.16725837321531, 1.15226075991385, 1.13829711098834, 1.12524190877505, 1.11299079244474),
        *(1.10145609357162, 1.09056348513411, 1.08024942745106, 1.07045919457758, 1.06114533019077),
        *(1.05226642581503, 1.04378614411707, 1.03567243073732, 1.0278968727451, 1.02043417226345),
        *(1.01326171139321, 1.00635919013311, 0.999708323124949, 0.993292584155381, 0.987096989695393),
        *(0.98110791455717, 0.975312934134512, 0.969700688771689, 0.964260766651027, 0.958983602256592),
        *(0.953860388001395, 0.948882997029509, 0.944043915545469, 0.939336183299237, 0.934753341079515),
        0.930289384251337,
    )
    expiry = 1.0
    forward = 0.039
    initial = _Sabr(0.3, 0.6, 0.02, 0.01)
    failures: list[str] = []
    for strike, expected in zip(_SABR_STRIKES, volatilities, strict=True):
        calculated = sabr_volatility(strike, forward, expiry, *initial)
        if not abs(expected - calculated) <= 1.0e-12:
            failures.append(f"volatility at {strike}: {calculated} instead of {expected}")

    guess = _Sabr(math.sqrt(0.2), 0.5, math.sqrt(0.4), 0.0)
    both = (True, False)
    for method in (Simplex(0.01), LevenbergMarquardt(1e-8, 1e-8, 1e-8)):
        for vega_weighted, *fixed in itertools.product(both, both, both, both, both):
            start = _start(initial, guess, fixed)
            fit = SABRInterpolation(
                _SABR_STRIKES,
                volatilities,
                expiry,
                forward,
                *start,
                *fixed,
                vega_weighted=vega_weighted,
                end_criteria=EndCriteria(100000, 100, 1e-8, 1e-8, 1e-8),
                optimization_method=method,
                error_accept=1e-10,
            )
            fit.update()
            failures += [
                f"{type(method).__name__}, {vega_weighted=}, {fixed=}: {error}"
                for error in _parameter_errors(fit, initial, 5.0e-8)
            ]
    assert not failures, "\n".join(failures)


def test_sabr_guess() -> None:
    """Table 3 of Le Floc'h and Kennedy, extended to normal volatilities and to shifts."""
    # expiry, alpha, nu, rho
    cases = (
        (0.058, 0.271, 1.010, -0.345),
        (0.153, 0.256, 0.933, -0.321),
        (0.230, 0.256, 0.820, -0.346),
        (0.479, 0.255, 0.629, -0.370),
        (0.729, 0.257, 0.528, -0.403),
        (1.227, 0.260, 0.448, -0.429),
        (1.726, 0.261, 0.392, -0.440),
        (2.244, 0.262, 0.355, -0.445),
        (2.742, 0.262, 0.329, -0.445),
        (3.241, 0.262, 0.310, -0.447),
        (4.239, 0.263, 0.284, -0.452),
    )
    forward = 2016.0
    beta = 1.0
    strikes = (forward * 0.95, forward, forward * 1.05)
    failures: list[str] = []
    for (expiry, alpha, nu, rho), volatility_type, shift in itertools.product(
        cases, (VolatilityType.ShiftedLognormal, VolatilityType.Normal), (0.0, 0.01, 0.1)
    ):
        vol_m, vol_0, vol_p = (
            shifted_sabr_volatility(k, forward, expiry, alpha, beta, nu, rho, shift, volatility_type) for k in strikes
        )
        k_m, k_0, k_p = strikes
        guess = _Sabr(
            *sabr_guess(k_m, vol_m, k_0, vol_0, k_p, vol_p, forward, expiry, beta, shift, volatility_type)
        )
        if not (
            abs(guess.alpha - alpha) <= 0.0001
            and guess.beta == beta
            and abs(guess.nu - nu) <= 0.01
            and abs(guess.rho - rho) <= 0.005
        ):
            failures.append(f"{expiry=}, {volatility_type.name}, {shift=}: {guess}, not {alpha=}, {nu=}, {rho=}")
    assert not failures, "\n".join(failures)


def test_kernel_interpolation() -> None:
    """The points are reproduced with every kernel, and the values between them are those of an implementation in R."""
    grid = (0.10, 0.25, 0.50, 0.75, 0.90)
    yd = (
        (11.275, 11.125, 11.250, 11.825, 12.625),
        (16.025, 13.450, 11.350, 10.150, 10.075),
        (10.300, 9.6375, 9.2000, 9.1125, 9.4000),
    )
    tolerance = 2.0e-5
    failures: list[str] = []
    for width, y in itertools.product((0.05, 0.50, 0.75, 1.65, 2.55), yd):
        f = KernelInterpolation(np.array(grid), np.array(y), GaussianKernel(0.0, width))
        failures += [
            f"width {width}, at {a}: {f(a)} instead of {b}"
            for a, b in zip(grid, y, strict=True)
            if not abs(b - f(a)) <= tolerance
        ]

    test_grid = (0.121, 0.279, 0.678, 0.790, 0.980)
    ytd = (
        (11.23847, 11.12003, 11.58932, 11.99168, 13.29650),
        (15.55922, 13.11088, 10.41615, 10.05153, 10.50741),
        (10.17473, 9.557842, 9.09339, 9.149687, 9.779971),
    )
    for y, expected in zip(yd, ytd, strict=True):
        f = KernelInterpolation(np.array(grid), np.array(y), GaussianKernel(0.0, 2.05))
        f.enable_extrapolation()
        failures += [
            f"at {a}: {f(a)} instead of {b}"
            for a, b in zip(test_grid, expected, strict=True)
            if not abs(b - f(a)) <= tolerance
        ]
    assert not failures, "\n".join(failures)


def _epanechnikov_kernel(u: float) -> float:
    return (3.0 / 4.0) * (1 - u * u) if abs(u) <= 1 else 0.0


def test_kernel_interpolation_2d() -> None:
    """The points are reproduced; the literature has no other values. The rows of the matrix are by y, in C++ by x."""
    failures: list[str] = []

    def check(tag: str, f: KernelInterpolation2D, x: Array, y: Array, z: Matrix) -> None:
        for j, row in enumerate(z):
            for i, expected in enumerate(row):
                calculated = f(float(x[i]), float(y[j]))
                if not abs(expected - calculated) <= 1.0e-10:
                    failures.append(f"{tag} at ({x[i]}, {y[j]}): {calculated} instead of {expected}")

    x = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    y = np.array([1.0, 2.0, 3.5])
    z = np.array(
        [
            [0.25, 0.24, 0.23, 0.20, 0.19, 0.20, 0.21, 0.22, 0.26, 0.29],
            [0.27, 0.26, 0.25, 0.22, 0.21, 0.22, 0.23, 0.24, 0.28, 0.31],
            [0.21, 0.22, 0.27, 0.29, 0.24, 0.28, 0.25, 0.22, 0.29, 0.30],
        ]
    )
    check("Gaussian", KernelInterpolation2D(x, y, z, GaussianKernel(0.0, 0.18)), x, y, z)

    x = np.array([80.0, 90.0, 100.0, 110.0])
    y = np.array([0.5, 0.7, 1.0, 2.0, 3.5, 4.5, 5.5, 6.5])
    z = np.array(
        [
            [10.25, 12.24, 14.23, 17.20],
            [12.25, 15.24, 16.23, 16.20],
            [12.25, 13.24, 13.23, 17.20],
            [13.25, 15.24, 12.23, 19.20],
            [14.25, 16.24, 13.23, 12.20],
            [15.25, 17.24, 14.23, 12.20],
            [16.25, 13.24, 15.23, 10.20],
            [14.25, 14.24, 16.23, 19.20],
        ]
    )
    f = KernelInterpolation2D(x, y, z, _epanechnikov_kernel)
    check("Epanechnikov", f, x, y, z)

    # other points in the same arrays
    x[:] = (60.0, 95.0, 105.0, 135.0)
    y[:] = (12.5, 13.7, 15.0, 19.0, 26.5, 27.5, 29.2, 36.5)
    f.update()
    check("updated Epanechnikov", f, x, y, z)
    assert not failures, "\n".join(failures)


def test_bicubic_derivatives() -> None:
    points = [i / 20.0 for i in range(100)]
    z = np.array([[b / 10 * math.sin(a) + math.cos(b) for a in points] for b in points])
    spline = BicubicSpline(np.array(points), np.array(points), z)

    failures: list[str] = []
    for y, x in itertools.product(points[5:95:10], points[5:95:10]):
        for name, calculated, expected in (
            ("f_x", spline.derivative_x(x, y), y / 10 * math.cos(x)),
            ("f_xx", spline.second_derivative_x(x, y), -y / 10 * math.sin(x)),
            ("f_y", spline.derivative_y(x, y), math.sin(x) / 10 - math.sin(y)),
            ("f_yy", spline.second_derivative_y(x, y), -math.cos(y)),
            ("f_xy", spline.derivative_xy(x, y), math.cos(x) / 10),
        ):
            if not abs(calculated - expected) <= 0.005:
                failures.append(f"{name} at ({x}, {y}): {calculated} instead of {expected}")
    assert not failures, "\n".join(failures)


def test_bicubic_update() -> None:
    """The spline sees a change of the matrix after ``update``."""
    x = np.array([i * 0.2 for i in range(6)])
    z = np.array([[a * (a + b) for a in x.tolist()] for b in x.tolist()])
    spline = BicubicSpline(x, x, z)
    old_result = spline(float(x[2]) + 0.1, float(x[4]))

    z[4, 3] += 1.0
    spline.update()
    assert abs(old_result - spline(float(x[2]) + 0.1, float(x[4]))) >= 0.5


def _with_error_of_order(exponent: float, factor: float) -> Callable[[float], float]:
    return lambda h: math.pi + factor * math.pow(h, exponent) + math.pow(factor * h, exponent + 1)


def test_unknown_richardson_extrapolation() -> None:
    """The order of convergence is found too, up to 15."""
    step_size = 0.01
    cases = ((1.0, 1.0), (1.0, -1.0), (2.0, 0.25), (2.0, -1.0), (3.0, 2.0), (3.0, -0.5), (4.0, 1.0), (4.0, 0.5))
    failures: list[str] = []
    for exponent, factor in cases:
        calculated = RichardsonExtrapolation(_with_error_of_order(exponent, factor), step_size).with_unknown_order(
            4.0, 2.0
        )
        if not abs(math.pi - calculated) <= math.pow(step_size, exponent + 1):
            failures.append(f"order {exponent}, factor {factor}: {calculated}")
    assert not failures, "\n".join(failures)

    high_order = RichardsonExtrapolation(_with_error_of_order(14.0, 1.0), 0.5).with_unknown_order(4.0, 2.0)
    assert abs(high_order - math.pi) <= 1e-12

    with pytest.raises(LibraryException):
        RichardsonExtrapolation(_with_error_of_order(16.0, 1.0), 0.5).with_unknown_order(4.0, 2.0)

    limit = RichardsonExtrapolation(lambda h: -math.cos(h), 0.01).with_unknown_order(4.0, 2.0)
    assert abs(limit + 1.0) <= 1e-6


def test_richardson_extrapolation() -> None:
    """The example of lecture notes of the University of Stuttgart: the limit of ``(1 + h)^(1/h)``."""
    extrapolation = RichardsonExtrapolation(lambda h: math.pow(1.0 + h, 1 / h), 0.1, 1.0)
    assert abs(extrapolation(2.0) - 2.71285) <= 0.00002
    assert abs(extrapolation() - 2.71285) <= 0.00002
    assert abs(extrapolation.with_unknown_order(4.0, 2.0) - 2.721376) <= 0.00002


def test_no_arb_sabr_interpolation() -> None:
    """Fits with beta fixed and every choice for the others find the parameters of the volatilities again.

    The starting alpha is 0.2 because of the condition that sigmaI is at most 1. C++ leaves out the simplex method, which
    does not leave some local minima, and fits with four free parameters.
    """
    volatilities = (
        *(0.773729077752926, 0.763916242454194, 0.754773878663612, 0.746222305031368, 0.738193023523582),
        *(0.730629785825930, 0.723484825471685, 0.716716812668892, 0.710290301049393, 0.704174528906769),
        *(0.698342635400901, 0.692771033345972, 0.687438902593476, 0.682327777297265, 0.677421206991904),
        *(0.672704476238547, 0.668164371832768, 0.663788984329375, 0.659567547226380, 0.655490294349232),
        *(0.651548341349061, 0.647733583657137, 0.644038608699086, 0.640456620061898, 0.636981371712714),
        *(0.633607110719560, 0.630328527192861, 0.627140710386248, 0.624039110072250, 0.621019502453590),
        0.618077959983455,
    )
    expiry = 1.0
    forward = 0.039
    initial = _Sabr(0.2, 0.6, 0.02, 0.01)
    failures: list[str] = []
    section = NoArbSabrSmileSection(forward=forward, sabr_params=initial, exercise_time=expiry)
    for strike, expected in zip(_SABR_STRIKES, volatilities, strict=True):
        calculated = section.volatility(strike)
        if not abs(expected - calculated) <= 1.0e-12:
            failures.append(f"volatility at {strike}: {calculated} instead of {expected}")

    beta_guess = 0.5
    guess = _Sabr(0.2 / math.pow(forward, beta_guess - 1.0), beta_guess, math.sqrt(0.4), 0.0)
    method = LevenbergMarquardt(1e-8, 1e-8, 1e-8)
    both = (True, False)
    for vega_weighted, *fixed in itertools.product(both, both, (True,), both, both):
        start = _start(initial, guess, fixed)
        fit = NoArbSabrInterpolation(
            _SABR_STRIKES,
            volatilities,
            expiry,
            forward,
            *start,
            *fixed,
            vega_weighted=vega_weighted,
            end_criteria=EndCriteria(100000, 100, 1e-8, 1e-8, 1e-8),
            optimization_method=method,
            error_accept=1e-10,
        )
        fit.update()
        failures += [f"{vega_weighted=}, {fixed=}: {e}" for e in _parameter_errors(fit, initial, 5.0e-6)]
    assert not failures, "\n".join(failures)


def test_sabr_single_cases() -> None:
    """A fit that QuantLib 1.4 ended with an exception."""
    fit = SABRInterpolation(
        [0.01, 0.01125, 0.0125, 0.01375, 0.0150],
        [0.1667, 0.2020, 0.2785, 0.3279, 0.3727],
        0.3833,
        0.011025,
        None,
        0.25,
        None,
        None,
        False,
        True,
        False,
        False,
    )
    fit.update()
    assert fit.max_error() <= 0.01
    assert fit.rms_error() <= 0.01


def test_transformations() -> None:
    """``direct`` gives valid parameters, and ``inverse`` leads back to them."""
    size = 25.0  # of the cube of the arguments
    n = 100000
    fixed = [False] * 4
    params = [0.0] * 4
    forward = 0.03
    sabr, no_arb_sabr = SABRSpecs(), NoArbSabrSpecs()
    halton = HaltonRsg(4, 42, False, False)

    failures: list[str] = []
    for _ in range(1000000):
        x = np.array([2.0 * size * s - size for s in halton.next_sequence().value.tolist()])

        y = sabr.direct(x, fixed, params, forward)
        parameters = y.tolist()
        validate_sabr_parameters(*parameters)
        z = sabr.direct(sabr.inverse(y, fixed, params, forward), fixed, params, forward).tolist()
        if not all(close(a, b, n) for a, b in zip(z, parameters, strict=True)):
            failures.append(f"SABR: direct(inverse({parameters})) = {z}")

        y = no_arb_sabr.direct(x, fixed, params, forward)
        parameters = y.tolist()
        # what the constructor of the model checks, which would take too long
        alpha, beta, nu, rho = parameters
        sigma_i = alpha * math.pow(forward, beta - 1.0)
        assert BETA_MIN <= beta <= BETA_MAX, parameters
        assert SIGMA_I_MIN <= sigma_i <= SIGMA_I_MAX, parameters
        assert NU_MIN <= nu <= NU_MAX, parameters
        assert RHO_MIN <= rho <= RHO_MAX, parameters
        z = no_arb_sabr.direct(no_arb_sabr.inverse(y, fixed, params, forward), fixed, params, forward).tolist()
        if not all(close(a, b, n) for a, b in zip(z, parameters, strict=True)):
            failures.append(f"no-arbitrage SABR: direct(inverse({parameters})) = {z}")
    assert not failures, "\n".join(failures[:20])


def test_floch_kennedy_sabr_is_smooth_around_atm() -> None:
    f0, alpha, nu, rho, beta, t = 1.1, 0.35, 1.1, 0.25, 0.3, 2.1
    strike = f0
    assert abs(sabr_floch_kennedy_volatility(strike, f0, t, alpha, beta, nu, rho) - 0.3963883944) <= 1e-8

    failures: list[str] = []
    k = 0.996 * strike
    v = sabr_floch_kennedy_volatility(k, f0, t, alpha, beta, nu, rho)
    while k < 1.004 * strike:
        vt = sabr_floch_kennedy_volatility(k, f0, t, alpha, beta, nu, rho)
        if not abs(v - vt) <= 1e-5:
            failures.append(f"{v} below and {vt} at {k}")
        v = vt
        k += 0.0001 * strike
    assert not failures, "\n".join(failures)


def test_le_floch_kennedy_sabr_example() -> None:
    """F. Le Floc'h and G. Kennedy, "Explicit SABR Calibration through Simple Expansions"."""
    f0, alpha, nu, rho, beta, t = 1.0, 0.35, 1.0, 0.25, 0.25, 2.0
    expected = {1.0: 0.408702473958, 1.5: 0.428489933046, 0.5: 0.585701651161}
    calculated = {k: sabr_floch_kennedy_volatility(k, f0, t, alpha, beta, nu, rho) for k in expected}
    assert all(abs(calculated[k] - expected[k]) <= 1e-8 for k in expected), calculated


def test_lagrange_interpolation() -> None:
    """Values of the R package pracma."""
    x = (-1.0, -0.5, -0.25, 0.1, 0.4, 0.75, 0.96)
    f = LagrangeInterpolation(np.array(x), np.array([abs(a) + 0.5 * a - a * a for a in x]))
    references = (
        *(-0.5000000000000000, -0.5392414024347419, -0.5591485962711904, -0.5629199661387594),
        *(-0.5534414777017116, -0.5333043347921566, -0.5048221831582063, -0.4700478608272949),
        *(-0.4307896950846587, -0.3886273460669714, -0.3449271969711449, -0.3008572908782903),
        *(-0.2574018141928359, -0.2153751266968088, -0.1754353382192734, -0.1380974319209344),
        *(-0.1037459341938971, -0.0726471311765894, -0.0449608318838433, -0.0207516779521373),
        *(0.0000000000000000, 0.0173877793964286, 0.0315691961126723, 0.0427562482700356),
        *(0.0512063534145595, 0.0572137590808174, 0.0611014067405497, 0.0632132491361394),
        *(0.0639070209989264, 0.0635474631523613, 0.0625000000000000, 0.0611248703983366),
        *(0.0597717119144768, 0.0587745984686508, 0.0584475313615655, 0.0590803836865967),
        *(0.0609352981268212, 0.0642435381368876, 0.0692027925097279, 0.0759749333281079),
        *(0.0846842273010179, 0.0954160004849021, 0.1082157563897290, 0.1230887474699003),
        *(0.1400000000000001, 0.1588747923353829, 0.1795995865576031, 0.2020234135046815),
        *(0.2259597111862140, 0.2511886165833182, 0.2774597108334206, 0.3044952177998833),
        *(0.3319936560264689, 0.3596339440766487, 0.3870799592577457, 0.4139855497299214),
        *(0.4400000000000001, 0.4647739498001331, 0.4879657663513030, 0.5092483700116673),
        *(0.5283165133097421, 0.5448945133624253, 0.5587444376778583, 0.5696747433431296),
        *(0.5775493695968156, 0.5822972837863635, 0.5839224807103117, 0.5825144353453510),
        *(0.5782590089582251, 0.5714498086024714, 0.5625000000000000, 0.5519545738075141),
        *(0.5405030652677689, 0.5289927272456703, 0.5184421566492137, 0.5100553742352614),
        *(0.5052363578001620, 0.5056040287552059, 0.5130076920869246),
    )
    failures = [
        f"at {-1.0 + i * 0.025}: {f(-1.0 + i * 0.025)} instead of {expected}"
        for i, expected in enumerate(references)
        if not abs(f(-1.0 + i * 0.025) - expected) <= 50 * QL_EPSILON
    ]
    assert len(references) == 79
    assert not failures, "\n".join(failures)


def test_lagrange_interpolation_at_support_point() -> None:
    """Within a hundred epsilons of a point the value is the one of the point."""
    n = 5
    x = [i / n for i in range(n)]
    f = LagrangeInterpolation(np.array(x), np.array([1.0 / (1.0 - a) for a in x]))
    failures: list[str] = []
    for a in x[1:-1]:
        expected = 1.0 / (1.0 - a)
        z = a - 100 * QL_EPSILON
        while z < a + 100 * QL_EPSILON:
            if not abs(f(z) - expected) <= 5e-12:
                failures.append(f"at {z!r}: {f(z)} instead of {expected}")
            z += 2 * QL_EPSILON
    assert not failures, "\n".join(failures)


def test_lagrange_interpolation_derivative() -> None:
    f = LagrangeInterpolation(np.array([-1.0, -0.3, 0.1, 0.3, 0.9]), np.array([2.0, 3.0, 6.0, 3.0, -1.0]))
    eps = math.sqrt(QL_EPSILON)
    failures: list[str] = []
    x = -1.0
    while x <= 0.9:
        calculated = f.derivative(x, allow_extrapolation=True)
        expected = (f(x + eps, allow_extrapolation=True) - f(x - eps, allow_extrapolation=True)) / (2 * eps)
        if not abs(expected - calculated) <= 25 * eps:
            failures.append(f"at {x}: {calculated} instead of {expected}")
        x += 0.01
    assert not failures, "\n".join(failures)


def test_lagrange_interpolation_on_chebyshev_points() -> None:
    """The example of J. P. Berrut and L. N. Trefethen, "Barycentric Lagrange Interpolation"."""
    n = 50
    nodes = [math.cos((2 * i + 1) * math.pi / (2 * n + 2)) for i in range(n + 1)]
    f = LagrangeInterpolation(np.array(nodes), np.array([math.exp(a) / math.cos(a) for a in nodes]))
    failures: list[str] = []
    x = -1.0
    while x <= 1.0:
        calculated = f(x, allow_extrapolation=True)
        expected = math.exp(x) / math.cos(x)
        if not abs(expected - calculated) <= 1e-13:
            failures.append(f"at {x}: {calculated} instead of {expected}")

        calculated = f.derivative(x, allow_extrapolation=True)
        expected = math.exp(x) * (math.cos(x) + math.sin(x)) / (math.cos(x) * math.cos(x))
        if not abs(expected - calculated) <= 1e-11:
            failures.append(f"derivative at {x}: {calculated} instead of {expected}")
        x += 0.03
    assert not failures, "\n".join(failures)


def test_b_splines() -> None:
    """Values of the R package splines2."""
    knots = (-1.0, 0.5, 0.75, 1.2, 3.0, 4.0, 5.0)
    p = 2
    spline = BSpline(p, len(knots) - p - 2, knots)
    references = (
        (0, -0.95, 9.5238095238e-04),
        (0, -0.01, 0.37337142857),
        (0, 0.49, 0.84575238095),
        (0, 1.21, 0.0),
        (1, 1.49, 0.562987654321),
        (1, 1.59, 0.490888888889),
        (2, 1.99, 0.62429409171),
        (3, 1.19, 0.0),
        (3, 1.99, 0.12382936508),
        (3, 3.59, 0.765914285714),
    )
    failures = [
        f"spline {i} at {x}: {spline(i, x)} instead of {expected}"
        for i, x, expected in references
        if not abs(spline(i, x) - expected) <= 1e-10
    ]
    assert not failures, "\n".join(failures)


def test_backward_flat_on_single_point() -> None:
    knot, value = 1.0, 2.5
    f = BackwardFlat().interpolate(np.array([knot]), np.array([value]))
    failures: list[str] = []
    for x in (-1.0, 1.0, 2.0, 3.0):
        if not close_enough(f(x, allow_extrapolation=True), value):
            failures.append(f"at {x}: {f(x, allow_extrapolation=True)}")
        primitive = f.primitive(x, allow_extrapolation=True)
        if not close_enough(primitive, value * (x - knot)):
            failures.append(f"primitive at {x}: {primitive}")
    assert not failures, "\n".join(failures)


def test_chebyshev_interpolation() -> None:
    functions: dict[str, Callable[[float], float]] = {
        "sin": math.sin,
        "cos": math.cos,
        "e^(-x*x)": lambda x: math.exp(-x * x),
    }
    failures: list[str] = []
    for (n, tolerance), (name, function) in itertools.product(((11, 1e-5), (20, 1e-11)), functions.items()):
        f = ChebyshevInterpolation(n, function)
        x = -0.99
        while x < 1.0:
            if not abs(f(x) - function(x)) <= tolerance:
                failures.append(f"{name}, {n} nodes, at {x}: {f(x)} instead of {function(x)}")
            x += 0.01
    assert not failures, "\n".join(failures)


def test_chebyshev_interpolation_on_nodes() -> None:
    """On the nodes and within fifty epsilons of them."""
    failures: list[str] = []
    for points_type in (PointsType.FirstKind, PointsType.SecondKind):
        nodes = chebyshev_nodes_canonical(7, points_type).tolist()
        f = ChebyshevInterpolation(values=[math.sin(x) for x in nodes], points_type=points_type)
        for node in nodes:
            points = [node, *(node + i * QL_EPSILON for i in range(-50, 50))]
            failures += [
                f"{points_type.name}, at {x!r}: {f(x, allow_extrapolation=True)} instead of {math.sin(x)}"
                for x in points
                if not abs(f(x, allow_extrapolation=True) - math.sin(x)) <= 10 * QL_EPSILON
            ]
    assert not failures, "\n".join(failures)


def test_chebyshev_interpolation_update_y() -> None:
    f = ChebyshevInterpolation(values=[1.0, 4.0, 7.0, 4.0])
    yd = [6.0, 4.0, 5.0, 6.0]
    f.update_y(yd)
    values = [f(node, allow_extrapolation=True) for node in f.nodes().tolist()]
    assert all(abs(a - b) <= 10 * QL_EPSILON for a, b in zip(values, yd, strict=True)), values


_NA = math.nan
_FULL = ((1.0, 2.0, 4.0), (6.0, 6.5, 7.0), (5.0, 3.0, 2.0))
_GRID_124 = (1.0, 2.0, 4.0)
_GRID_137 = (1.0, 3.0, 7.0)


def _with_a_gap(row: int, column: int) -> np.ndarray:
    matrix = np.array(_FULL)
    matrix[row, column] = _NA
    return matrix


def test_laplace_interpolation() -> None:
    tolerance = 1e-12  # in percent
    failures: list[str] = []

    def check(tag: str, calculated: float, expected: float, percent: float = tolerance) -> None:
        if not _close_in_percent(calculated, expected, percent):
            failures.append(f"{tag}: {calculated} instead of {expected}")

    matrix = np.array(_FULL)
    laplace_interpolation(matrix)
    for i, j in ((0, 0), (0, 2), (2, 0), (2, 1)):
        check(f"full matrix, ({i}, {j})", matrix[i, j], _FULL[i][j])

    # row and column of the gap, its value, and the coordinates of the columns and of the rows if they are not equidistant
    gaps: tuple[tuple[int, int, float, Sequence[float] | None, Sequence[float] | None], ...] = (
        # inside
        (1, 1, 4.5, None, None),
        # on the edges
        (0, 1, 2.5, None, None),
        (1, 0, 3.0, None, None),
        (2, 1, 3.5, None, None),
        (1, 2, 3.0, None, None),
        # in the corners
        (0, 0, 4.0, None, None),
        (2, 0, 4.5, None, None),
        (2, 2, 5.0, None, None),
        (0, 2, 4.5, None, None),
        # the same with coordinates
        (1, 1, 26.0 / 6.0, _GRID_124, _GRID_124),
        (0, 1, 6.0 / 3.0, _GRID_124, _GRID_124),
        (1, 0, 7.0 / 3.0, _GRID_124, _GRID_124),
        (2, 1, 12.0 / 3.0, _GRID_124, _GRID_124),
        (1, 2, 10.0 / 3.0, _GRID_124, _GRID_124),
        (0, 0, 10.0 / 3.0, _GRID_124, _GRID_137),
        (2, 0, 18.0 / 5.0, _GRID_124, _GRID_137),
        (2, 2, 13.0 / 3.0, _GRID_124, _GRID_137),
        (0, 2, 16.0 / 3.0, _GRID_124, (1.0, 2.0, 3.0)),
    )
    for i, j, expected, x, y in gaps:
        matrix = _with_a_gap(i, j)
        laplace_interpolation(matrix, x, y)
        check(f"gap at ({i}, {j}), {x=}, {y=}", matrix[i, j], expected)
        if (i, j) == (1, 1) and x is None:
            check("a value beside the gap", matrix[2, 1], 3.0)

    for name, shape in (("column", (6, 1)), ("row", (1, 6))):
        matrix = np.array([_NA, _NA, 3.0, 5.0, 7.0, _NA]).reshape(shape)
        laplace_interpolation(matrix)
        for k, expected in ((0, 3.0), (1, 3.0), (5, 7.0)):
            check(f"one {name}, {k}", matrix.ravel()[k], expected)

    for name, value, expected in (("given", 1.0, 1.0), ("missing", _NA, 0.0)):
        matrix = np.array([[value]])
        laplace_interpolation(matrix)
        check(f"one {name} value", matrix[0, 0], expected)

    check("no point", LaplaceInterpolation(lambda _: _NA, [])([]), 0.0)

    # a case from practice, which needs more iterations
    tx = (
        *(0.0849315, 0.257534, 0.509589, 1.00548, 2.00274, 3.00274, 4.00274),
        *(5.00548, 7.00822, 10.0082, 15.011, 20.0137, 30.0219, 70.0493),
    )
    ty = (0.25, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 100.0)
    matrix = np.full((12, 14), _NA)
    # in each row the first column with a value and the one after the last
    given = (
        *((2, 13), (2, 13), (4, 13), (2, 13), (2, 13), (3, 13)),
        *((3, 13), (3, 13), (3, 12), (4, 12), (5, 12), (0, 0)),
    )
    for row, (first, last) in zip(matrix, given, strict=True):
        row[first:last] = 1.0
    laplace_interpolation(matrix, tx, ty, 1e-6, 100)
    for (i, j), value in np.ndenumerate(matrix):
        check(f"({i}, {j})", value, 1.0, 0.1)
    assert not failures, "\n".join(failures)


def test_flat_extrapolation() -> None:
    x = (0.0, 1.0, 2.0, 3.0, 4.0)
    y = (5.0, 3.0, 4.0, 2.0, 1.0)
    cubic = CubicNaturalSpline(np.array(x), np.array(y))
    cubic.enable_extrapolation()
    f = FlatExtrapolator(cubic)
    failures: list[str] = []

    def check(tag: str, calculated: float, expected: float) -> None:
        if not abs(calculated - expected) <= 1.0e-12:
            failures.append(f"{tag}: {calculated} instead of {expected}")

    # not allowed by default
    with pytest.raises(LibraryException):
        f(-1.0)
    f.enable_extrapolation()

    for a, b in zip(x, y, strict=True):
        check(f"at {a}", f(a), b)
    for a, b in itertools.pairwise(x):
        check(f"at {(a + b) / 2.0}", f((a + b) / 2.0), cubic((a + b) / 2.0))
    for a in (-2.0, -1.0, -0.01):
        check(f"at {a}", f(a), y[0])
    for a in (4.01, 5.0, 10.0):
        check(f"at {a}", f(a), y[-1])

    for a in (-1.0, 5.0):
        check(f"derivative at {a}", f.derivative(a), 0.0)
        check(f"second derivative at {a}", f.second_derivative(a), 0.0)
    for a in (0.5, 1.5, 2.5, 3.5):
        check(f"derivative at {a}", f.derivative(a), cubic.derivative(a))
        check(f"second derivative at {a}", f.second_derivative(a), cubic.second_derivative(a))
        check(f"primitive at {a}", f.primitive(a), cubic.primitive(a))
    check("primitive at -1", f.primitive(-1.0), cubic.primitive(x[0]) + y[0] * (-1.0 - x[0]))
    check("primitive at 5", f.primitive(5.0), cubic.primitive(x[-1]) + y[-1] * (5.0 - x[-1]))

    assert len(f.x_values) == len(f.y_values) == len(x)
    for i in range(len(x)):
        check(f"x value {i}", float(f.x_values[i]), x[i])
        check(f"y value {i}", float(f.y_values[i]), y[i])

    assert f.is_in_range(2.0)
    assert not f.is_in_range(-1.0)

    f.update()
    check("at 2 after an update", f(2.0), cubic(2.0))
    assert not failures, "\n".join(failures)
