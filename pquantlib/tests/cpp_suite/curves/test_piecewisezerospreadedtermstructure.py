"""Curves with an interpolated term structure of zero-rate spreads.

# C++ parity: test-suite/piecewisezerospreadedtermstructure.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.cubic_interpolation import Cubic, DerivativeApprox
from pquantlib.math.interpolations.forward_flat import ForwardFlatInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_.piecewise_zero_spreaded_term_structure import (
    InterpolatedPiecewiseZeroSpreadedTermStructure,
    PiecewiseZeroSpreadedTermStructure,
)
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.time_unit import TimeUnit

_DAYS = TimeUnit.Days
_MONTHS = TimeUnit.Months
_COMPOUNDING = Compounding.Continuous
_TOLERANCE = 1e-9


class CommonVars:
    def __init__(self) -> None:
        self.calendar = TARGET()
        self.today = Date.from_ymd(9, Month.June, 2009)
        self.day_count = Actual360()
        self.settlement_date = self.calendar.advance(self.today, 2, _DAYS)
        ObservableSettings().evaluation_date = self.today
        ts = [13, 41, 75, 165, 256, 345, 524, 703]
        rates = [0.035, 0.035, 0.033, 0.034, 0.034, 0.036, 0.037, 0.039, 0.040]
        dates = [self.settlement_date, *(self.advance(n, _DAYS) for n in ts)]
        self.term_structure = InterpolatedZeroCurve(dates, rates, self.day_count)

    def advance(self, n: int, unit: TimeUnit) -> Date:
        return self.calendar.advance(self.today, n, unit)

    def time(self, n: int, unit: TimeUnit, start: Date | None = None) -> float:
        return self.day_count.year_fraction(self.today if start is None else start, self.advance(n, unit))


_Spreads = Sequence[tuple[int, TimeUnit, float]]


def _spreaded(common: CommonVars, spreads: _Spreads, *args: Any) -> InterpolatedPiecewiseZeroSpreadedTermStructure:
    curve_type = InterpolatedPiecewiseZeroSpreadedTermStructure if args else PiecewiseZeroSpreadedTermStructure
    return curve_type(
        common.term_structure,
        [SimpleQuote(spread) for _, _, spread in spreads],
        [common.advance(n, unit) for n, unit, _ in spreads],
        *args,
    )


def _zero(curve: YieldTermStructure, t: float) -> float:
    return curve.zero_rate(t, _COMPOUNDING).rate()


def _check_spread(common: CommonVars, curve: YieldTermStructure, t: float, spread: float) -> None:
    assert abs(_zero(curve, t) - (_zero(common.term_structure, t) + spread)) <= _TOLERANCE


def test_flat_interpolation_left() -> None:
    common = CommonVars()
    spreaded = _spreaded(common, [(8, _MONTHS, 0.02), (15, _MONTHS, 0.03)])
    _check_spread(common, spreaded, common.time(6, _MONTHS), 0.02)


def test_flat_interpolation_right() -> None:
    common = CommonVars()
    spreaded = _spreaded(common, [(8, _MONTHS, 0.02), (15, _MONTHS, 0.03)])
    spreaded.enable_extrapolation()
    _check_spread(common, spreaded, common.time(20, _MONTHS), 0.03)


def test_linear_interpolation_multiple_spreads() -> None:
    common = CommonVars()
    spreads = [(90, _DAYS, 0.02), (150, _DAYS, 0.02), (30, _MONTHS, 0.035), (40, _MONTHS, 0.04)]
    _check_spread(common, _spreaded(common, spreads), common.time(120, _DAYS), 0.02)


def test_linear_interpolation() -> None:
    common = CommonVars()
    spreaded = _spreaded(
        common, [(100, _DAYS, 0.02), (150, _DAYS, 0.03)], _COMPOUNDING, Frequency.NoFrequency, LinearInterpolation
    )
    d0 = common.advance(100, _DAYS)
    m = (0.03 - 0.02) / common.time(150, _DAYS, d0)
    expected = m * common.time(120, _DAYS, d0) + 0.054
    t = common.time(120, _DAYS, common.settlement_date)
    assert abs(_zero(spreaded, t) - expected) <= _TOLERANCE


def test_forward_flat_interpolation() -> None:
    common = CommonVars()
    spreaded = _spreaded(
        common, [(75, _DAYS, 0.02), (260, _DAYS, 0.03)], _COMPOUNDING, Frequency.NoFrequency, ForwardFlatInterpolation
    )
    _check_spread(common, spreaded, common.time(100, _DAYS), 0.02)


def test_backward_flat_interpolation() -> None:
    common = CommonVars()
    spreads = [(100, _DAYS, 0.02), (200, _DAYS, 0.03), (300, _DAYS, 0.04)]
    spreaded = _spreaded(common, spreads, _COMPOUNDING, Frequency.NoFrequency, BackwardFlatInterpolation)
    _check_spread(common, spreaded, common.time(110, _DAYS), 0.03)


def test_default_interpolation() -> None:
    common = CommonVars()
    spreaded = _spreaded(common, [(75, _DAYS, 0.02), (160, _DAYS, 0.02)])
    _check_spread(common, spreaded, common.time(100, _DAYS), 0.02)


def test_set_interpolation_factory() -> None:
    common = CommonVars()
    spreads = [(8, _MONTHS, 0.02), (15, _MONTHS, 0.03), (25, _MONTHS, 0.01)]
    spline = Cubic(DerivativeApprox.Spline, monotonic=False)
    spreaded = _spreaded(common, spreads, _COMPOUNDING, Frequency.NoFrequency, spline.interpolate)
    _check_spread(common, spreaded, common.time(11, _MONTHS), 0.026065770863)


def test_max_date() -> None:
    common = CommonVars()
    spreaded = _spreaded(common, [(8, _MONTHS, 0.02), (15, _MONTHS, 0.03)])
    assert spreaded.max_date() == min(common.term_structure.max_date(), common.advance(15, _MONTHS))


def test_quote_changing() -> None:
    common = CommonVars()
    spread1, spread2 = SimpleQuote(0.02), SimpleQuote(0.03)
    spreaded = InterpolatedPiecewiseZeroSpreadedTermStructure(
        common.term_structure,
        [spread1, spread2],
        [common.advance(100, _DAYS), common.advance(150, _DAYS)],
        interpolator=BackwardFlatInterpolation,
    )
    t = common.time(120, _DAYS, common.settlement_date)
    _check_spread(common, spreaded, t, 0.03)
    spread2.set_value(0.025)
    _check_spread(common, spreaded, t, 0.025)
