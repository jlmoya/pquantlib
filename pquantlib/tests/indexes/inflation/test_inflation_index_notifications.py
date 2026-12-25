"""Whom an inflation index tells about a change of its curve, its fixings or its underlying index.

Reference: ``migration-harness/cpp/probes/java/indexes/inflation_index_notifications_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP, YYEUHICP
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.inflation.inflation_helpers import (
    YearOnYearInflationSwapHelper,
    ZeroCouponInflationSwapHelper,
)
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.inflation.seasonality import MultiplicativePriceSeasonality
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, bool]] = {
    c["name"]: c["expected"] for c in load("java/indexes/inflation/index/notifications")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_MATURITY = Date.from_ymd(16, Month.September, 2020)
_NODES = [Date.from_ymd(1, Month.July, 2015), Date.from_ymd(1, Month.July, 2025)]
_JUNE = Date.from_ymd(1, Month.June, 2015)
_LAG = Period(3, TimeUnit.Months)


def _zero_curve(rate: float) -> InterpolatedZeroInflationCurve:
    return InterpolatedZeroInflationCurve(_TODAY, _NODES, [rate, rate], Frequency.Monthly, Actual365Fixed())


def _yoy_curve(rate: float) -> InterpolatedYoYInflationCurve:
    return InterpolatedYoYInflationCurve(_TODAY, _NODES, [rate, rate], Frequency.Monthly, Actual365Fixed())


def _seasonality() -> MultiplicativePriceSeasonality:
    return MultiplicativePriceSeasonality(Date.from_ymd(1, Month.January, 2015), Frequency.Monthly, [1.0] * 12)


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


class _Market:
    def __init__(self) -> None:
        self.zero, self.yoy = _zero_curve(0.02), _yoy_curve(0.02)
        self.level = EUHICP(ts=self.zero)
        self.quoted = YYEUHICP(ts=self.yoy)
        self.ratio = YoYInflationIndex.from_underlying(self.level, ts=self.yoy)
        self.level_helper = ZeroCouponInflationSwapHelper(
            0.02, _LAG, _MATURITY, TARGET(), BusinessDayConvention.ModifiedFollowing, Actual365Fixed(), self.level,
            InterpolationType.Flat,
        )
        self.quoted_helper = self._yoy_helper(self.quoted)
        self.ratio_helper = self._yoy_helper(self.ratio)
        # they outlive the helpers, which hold them weakly in C++
        self.under_construction = _zero_curve(0.03)
        self.yoy_under_construction = _yoy_curve(0.03)

    def _yoy_helper(self, index: YoYInflationIndex) -> YearOnYearInflationSwapHelper:
        return YearOnYearInflationSwapHelper(
            0.02, _LAG, _MATURITY, TARGET(), BusinessDayConvention.ModifiedFollowing, Actual365Fixed(), index,
            InterpolationType.Flat, FlatForward.from_rate(_TODAY, 0.01, Actual365Fixed()),
        )

    def relink(self, zero: InterpolatedZeroInflationCurve | None) -> None:
        self.level.set_zero_inflation_term_structure(zero)

    def relink_yoy(self, yoy: InterpolatedYoYInflationCurve | None) -> None:
        self.quoted.set_yoy_inflation_term_structure(yoy)
        self.ratio.set_yoy_inflation_term_structure(yoy)

    def construct_curves(self) -> None:
        self.level_helper.set_term_structure(self.under_construction)
        self.quoted_helper.set_term_structure(self.yoy_under_construction)
        self.ratio_helper.set_term_structure(self.yoy_under_construction)
        self.under_construction.set_seasonality(_seasonality())
        self.yoy_under_construction.set_seasonality(_seasonality())


_CHANGES: dict[str, Callable[[_Market], object]] = {
    "another zero curve": lambda m: m.relink(_zero_curve(0.03)),
    "no zero curve": lambda m: m.relink(None),
    "change of the zero curve": lambda m: m.zero.set_seasonality(_seasonality()),
    "change of the zero curve it had before": lambda m: m.zero.set_seasonality(_seasonality()),
    "another yoy curve": lambda m: m.relink_yoy(_yoy_curve(0.03)),
    "change of the yoy curve": lambda m: m.yoy.set_seasonality(_seasonality()),
    "fixing of the level": lambda m: m.level.add_fixing(_JUNE, 100.0),
    "fixing of the quoted rate": lambda m: m.quoted.add_fixing(_JUNE, 0.01),
    "curve under construction of the level helper": lambda m: m.level_helper.set_term_structure(
        m.under_construction
    ),
    "curve under construction of the ratio helper": lambda m: m.ratio_helper.set_term_structure(
        m.yoy_under_construction
    ),
    "change of the curves under construction": lambda m: m.construct_curves(),
}


@pytest.mark.parametrize("change", _CASES)
def test_notifications_match_cpp(change: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    m = _Market()
    if change == "change of the zero curve it had before":
        m.relink(_zero_curve(0.03))
    flags = {name: _Flag() for name in ("level", "quoted", "ratio", "level helper", "quoted helper", "ratio helper")}
    m.level.register_with(flags["level"])
    m.quoted.register_with(flags["quoted"])
    m.ratio.register_with(flags["ratio"])
    m.level_helper.register_with(flags["level helper"])
    m.quoted_helper.register_with(flags["quoted helper"])
    m.ratio_helper.register_with(flags["ratio helper"])
    _CHANGES[change](m)
    assert {name: flag.up for name, flag in flags.items()} == _CASES[change]
