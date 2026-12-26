"""Tests for LocalVolSurface — cross-validated against L2-E probe.

The L2-E probe built the C++ surface over ``FlatForward(0%)`` curves on
both sides, so this fixture passes the same two curves. (The port used to
hard-code zero rates instead of taking the curves; see
``migration-harness/references/v143/eqfx/localvol.json`` for the
non-flat-curve cases that pin the corrected behaviour.)
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import (
    BlackVarianceSurface,
)
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import (
    BlackVolatilityTermStructure,
)
from pquantlib.termstructures.volatility.equity_fx.local_vol_surface import LocalVolSurface
from pquantlib.termstructures.volatility.equity_fx.no_except_local_vol_surface import NoExceptLocalVolSurface
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_REF = reference_reader.load("cluster/l2e")
_LVS = _REF["local_vol_surface"]


class _ParabolicVol(BlackVolatilityTermStructure):
    """A volatility with a slope and a curvature in the logarithm of the strike."""

    def __init__(self, slope: float, *, reference_date: Date, day_counter: DayCounter) -> None:
        super().__init__(reference_date=reference_date, calendar=NullCalendar(), day_counter=day_counter)
        self._slope = slope

    def max_date(self) -> Date:
        return Date.max_date()

    def min_strike(self) -> float:
        return 0.0

    def max_strike(self) -> float:
        return math.inf

    def _black_vol_impl(self, t: float, strike: float) -> float:
        x = math.log(strike / 100.0)
        return 0.8 + self._slope * x + 0.1 * x * x - 0.01 * t


def _make_local_vol_surface() -> LocalVolSurface:
    surf = BlackVarianceSurface(
        reference_date=Date.from_ymd(15, Month.June, 2026),
        calendar=NullCalendar(),
        dates=[
            Date.from_ymd(15, Month.September, 2026),
            Date.from_ymd(15, Month.December, 2026),
            Date.from_ymd(15, Month.June, 2027),
            Date.from_ymd(15, Month.June, 2028),
        ],
        strikes=[80.0, 100.0, 120.0],
        black_vol_matrix=np.asarray(
            [
                [0.20, 0.21, 0.22, 0.23],
                [0.10, 0.15, 0.20, 0.25],
                [0.20, 0.21, 0.22, 0.23],
            ],
            dtype=np.float64,
        ),
        day_counter=Actual365Fixed(),
    )
    flat_zero = FlatForward.from_rate(
        reference_date=Date.from_ymd(15, Month.June, 2026),
        forward_rate=0.0,
        day_counter=Actual365Fixed(),
    )
    return LocalVolSurface(
        black_ts=surf,
        risk_free_ts=flat_zero,
        dividend_ts=flat_zero,
        underlying=100.0,
    )


def test_local_vol_surface_delegates_reference_date() -> None:
    lvs = _make_local_vol_surface()
    assert lvs.reference_date() == Date.from_ymd(15, Month.June, 2026)


def test_local_vol_surface_delegates_max_date() -> None:
    lvs = _make_local_vol_surface()
    assert lvs.max_date() == Date.from_ymd(15, Month.June, 2028)


def test_local_vol_surface_delegates_min_max_strike() -> None:
    lvs = _make_local_vol_surface()
    assert lvs.min_strike() == 80.0
    assert lvs.max_strike() == 120.0


def test_local_vol_at_t_0p5_s100_matches_cpp() -> None:
    lvs = _make_local_vol_surface()
    # Dupire on a bilinear-variance surface with central FD in K and t.
    # LOOSE tier (1e-8) — finite-difference epsilon^2 error dominates,
    # and Python/C++ may sequence the same FP ops slightly differently
    # (the reference values come from the C++ probe with FlatForward(0%)
    # for both risk-free and dividend).
    tolerance.loose(
        lvs.local_vol_at_time(0.5, 100.0, extrapolate=True), _LVS["local_vol_t_0p5_s100"]
    )


def test_local_vol_at_t_0p75_s100_matches_cpp() -> None:
    lvs = _make_local_vol_surface()
    tolerance.loose(
        lvs.local_vol_at_time(0.75, 100.0, extrapolate=True),
        _LVS["local_vol_t_0p75_s100"],
    )


def test_local_vol_at_t_1p0_s100_matches_cpp() -> None:
    lvs = _make_local_vol_surface()
    tolerance.loose(
        lvs.local_vol_at_time(1.0, 100.0, extrapolate=True),
        _LVS["local_vol_t_1p0_s100"],
    )


@pytest.mark.parametrize("t", [0.0, 1.0e-5, 0.3, 1.7])
@pytest.mark.parametrize("steep", [False, True])
def test_a_row_has_the_volatilities_of_its_levels(t: float, steep: bool) -> None:
    """The levels where the surface is too steep raise the error of the first one, or get the given value."""
    reference_date = Date.from_ymd(15, Month.June, 2026)
    dc = Actual365Fixed()
    black_ts = _ParabolicVol(-0.9 if steep else -0.1, reference_date=reference_date, day_counter=dc)
    risk_free_ts = FlatForward.from_rate(reference_date, 0.07, dc)
    dividend_ts = FlatForward.from_rate(reference_date, 0.02, dc)
    surface = LocalVolSurface(
        black_ts=black_ts, risk_free_ts=risk_free_ts, dividend_ts=dividend_ts, underlying=100.0
    )
    levels = np.array([100.0, 55.0, 80.0, 140.0, 100.0 + 1.0e-9, 250.0])
    outcomes: list[float | str] = []
    for level in levels.tolist():
        try:
            outcomes.append(surface.local_vol_at_time(t, level, True))
        except LibraryException as e:
            outcomes.append(str(e))
    errors = [o for o in outcomes if isinstance(o, str)]
    if errors:
        with pytest.raises(LibraryException, match=re.escape(errors[0])):
            surface.local_vols_at_time(t, levels, True)
    else:
        assert surface.local_vols_at_time(t, levels, True).tolist() == outcomes
    replaced = [0.33 if isinstance(o, str) else o for o in outcomes]
    assert surface.local_vols_at_time(t, levels, True, 0.33).tolist() == replaced
    patient = NoExceptLocalVolSurface(
        black_ts=black_ts,
        risk_free_ts=risk_free_ts,
        dividend_ts=dividend_ts,
        underlying=100.0,
        illegal_local_vol_overwrite=0.33,
    )
    assert patient.local_vols_at_time(t, levels, True).tolist() == replaced
    assert (0 < len(errors) < levels.size) == (steep and t > 1.0)


def test_a_row_of_a_constant_volatility() -> None:
    reference_date = Date.from_ymd(15, Month.June, 2026)
    surface = BlackConstantVol(
        reference_date=reference_date, calendar=NullCalendar(), day_counter=Actual365Fixed(), volatility=0.3
    )
    assert surface.black_variances_at_time(1.7, np.array([80.0, 120.0])).tolist() == [
        surface.black_variance_at_time(1.7, 80.0)
    ] * 2
