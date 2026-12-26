"""Cross-validate Polynomial2DSpline against the W7-D C++ probe.

Probe source: migration-harness/cpp/probes/cluster_w7d/probe.cpp
Reference:    migration-harness/references/cluster/w7d.json

The probe grid is ``x = [1,2,3,4,5]`` (maturities, spline direction),
``y = [0.01,0.02,0.03,0.04]`` (strikes, parabolic direction), with
``z[i][k] = 100*y[i]^2 + 5*x[k] + 2*y[i]*x[k]`` (rows = y, cols = x).
"""

from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.polynomial_2d_spline import Polynomial, Polynomial2DSpline
from pquantlib.testing import reference_reader, tolerance

_SIZE_MISMATCH = r"^size mismatch of the interpolation data$"


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("cluster/w7d")


def _make() -> Polynomial2DSpline:
    xs = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    ys = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    z = np.empty((ys.shape[0], xs.shape[0]), dtype=np.float64)
    for i, y in enumerate(ys):
        for k, x in enumerate(xs):
            z[i, k] = 100.0 * y * y + 5.0 * x + 2.0 * y * x
    return Polynomial2DSpline(xs, ys, z)


def test_pillars_match_cpp(cpp: dict[str, Any]) -> None:
    # At the grid pillars, the parabolic-then-spline construction must
    # reproduce the input surface (both 1-D interpolations are exact at
    # their nodes).
    s = _make()
    tolerance.tight(s(1.0, 0.01), cpp["poly2d_pillar_x1_y0.01"])
    tolerance.tight(s(3.0, 0.02), cpp["poly2d_pillar_x3_y0.02"])
    tolerance.tight(s(5.0, 0.04), cpp["poly2d_pillar_x5_y0.04"])


def test_interior_matches_cpp(cpp: dict[str, Any]) -> None:
    s = _make()
    tolerance.tight(s(2.5, 0.025), cpp["poly2d_interior_x2.5_y0.025"])
    tolerance.tight(s(4.2, 0.015), cpp["poly2d_interior_x4.2_y0.015"])
    tolerance.tight(s(1.5, 0.035), cpp["poly2d_interior_x1.5_y0.035"])


def test_pillars_reproduce_input() -> None:
    # Independent of the probe: pillar reproduction across the whole grid.
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [0.01, 0.02, 0.03, 0.04]
    s = _make()
    for y in ys:
        for x in xs:
            expected = 100.0 * y * y + 5.0 * x + 2.0 * y * x
            tolerance.tight(s(x, y), expected)


def test_extrapolation_allowed_by_default_in_value() -> None:
    # The C++ surface always evaluates with extrapolation enabled in both
    # directions; our base ``Interpolation2D`` still guards the public
    # ``__call__`` range check unless extrapolation is enabled.
    s = _make()
    # In-range query works without enabling extrapolation.
    _ = s(2.0, 0.02)
    # Out-of-range raises unless extrapolation is enabled.
    with pytest.raises(LibraryException):
        _ = s(6.0, 0.02)
    s.enable_extrapolation()
    _ = s(6.0, 0.02)  # no raise once enabled


def test_row_mismatch_is_rejected_at_construction() -> None:
    # QuantLib v1.44.1 polynomial2Dspline.hpp:45-49 checks rows before fitting.
    grid = np.arange(4, dtype=np.float64)
    with pytest.raises(LibraryException, match=_SIZE_MISMATCH):
        Polynomial2DSpline(grid, grid, np.ones((3, 4)))


def test_column_mismatch_is_rejected_at_evaluation() -> None:
    # QuantLib v1.44.1 polynomial2Dspline.hpp:51-64 checks the sampled section.
    grid = np.arange(4, dtype=np.float64)
    s = Polynomial2DSpline(grid, grid, np.ones((4, 3)))
    with pytest.raises(LibraryException, match=_SIZE_MISMATCH):
        s(1.0, 1.0)


def test_update_can_make_a_narrow_section_match_the_x_grid() -> None:
    # QuantLib v1.44.1 polynomial2Dspline.hpp:47-64 appends two columns per fit.
    grid = np.arange(4, dtype=np.float64)
    z = grid[:2] + 2.0 * grid[:, None]
    s = Polynomial2DSpline(grid, grid, z)
    with pytest.raises(LibraryException, match=_SIZE_MISMATCH):
        s(1.0, 1.0)

    z[1, 1] = 13.0
    s.update()
    tolerance.exact(s(1.0, 1.5), 14.0)
    tolerance.tight(s(3.0, 1.5), 9.625000000000002)

    s.update()
    with pytest.raises(LibraryException, match=_SIZE_MISMATCH):
        s(1.0, 1.0)


def test_update_appends_columns_and_value_rejects_the_section() -> None:
    # QuantLib v1.44.1 polynomial2Dspline.hpp:47-64 and interpolation2d.hpp:66,141-144,176-178.
    grid = np.arange(4, dtype=np.float64)
    s = Polynomial2DSpline(grid, grid, grid + 2.0 * grid[:, None])
    shared = copy(s)
    tolerance.exact(s(1.0, 1.0), 3.0)

    for count in (8, 12):
        shared.update()
        with pytest.raises(LibraryException, match=_SIZE_MISMATCH):
            s(1.0, 1.0)
        with pytest.raises(LibraryException, match=_SIZE_MISMATCH):
            shared(2.5, 1.5)
        assert len(s.impl.polynomials) == count
        with pytest.raises(
            LibraryException,
            match=r"^interpolation range is \[0, 3\] x \[0, 3\]: extrapolation at \(4, 1\) not allowed$",
        ):
            s(4.0, 1.0)
        with pytest.raises(LibraryException, match=_SIZE_MISMATCH):
            s(4.0, 1.0, allow_extrapolation=True)


def test_columns_use_live_matrix_values_and_cached_coefficients() -> None:
    # QuantLib v1.44.1 polynomial2Dspline.hpp:51-55 and cubicinterpolation.hpp:780-783.
    xs = np.arange(5, dtype=np.float64)
    ys = np.arange(3, dtype=np.float64)
    z = xs + 2.0 * ys[:, None]
    s = Polynomial.interpolate(xs, ys, z)
    tolerance.exact(s(1.0, 1.5), 4.0)
    z[1, 1] = 13.0
    tolerance.exact(s(1.0, 1.0), 13.0)
    tolerance.exact(s(1.0, 1.5), 14.0)

    fresh = Polynomial.interpolate(xs, ys, z)
    for _ in range(2):
        s.update()
        with pytest.raises(LibraryException, match=_SIZE_MISMATCH):
            s(1.0, 1.5)
        tolerance.exact(fresh(1.0, 1.5), 11.5)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ((0.0, 0.0, 1.0, 1.0), (0.0, 0.15625, 1.0)),
        ((2.0, 2.0, -1.0, -1.0), (2.0, 1.53125, -1.0)),
    ],
)
def test_monotonic_x_section_before_update(
    row: tuple[float, ...], expected: tuple[float, ...]
) -> None:
    # QuantLib v1.44.1 polynomial2Dspline.hpp:66-72 filters the natural spline in x.
    grid = np.arange(4, dtype=np.float64)
    s = Polynomial2DSpline(grid, grid, np.tile(row, (4, 1)))
    for x, value in zip((0.5, 1.25, 2.5), expected, strict=True):
        tolerance.exact(s(x, 1.0), value)
