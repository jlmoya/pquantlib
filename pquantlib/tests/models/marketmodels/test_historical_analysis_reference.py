"""Statistics of historical rates and of the forward rates of curves built on them.

One fixing is missing and one cannot be reached by a curve.

Reference: ``migration-harness/cpp/probes/java/models/marketmodels/historical_analysis_probe.cpp``.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_linear import LogLinearInterpolation
from pquantlib.math.statistics.sequence_statistics import SequenceStatistics
from pquantlib.models.marketmodels.historical_forward_rates_analysis import (
    HistoricalForwardRatesAnalysisImpl,
)
from pquantlib.models.marketmodels.historical_rates_analysis import HistoricalRatesAnalysis
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.yield_traits import Discount, ForwardRate, ZeroYield
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c for c in load("java/models/marketmodels/historical/analysis")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_FIRST, _LAST = Date.from_ymd(5, Month.January, 2015), Date.from_ymd(27, Month.March, 2015)
_MISSING, _IMPOSSIBLE = Date.from_ymd(27, Month.January, 2015), Date.from_ymd(17, Month.February, 2015)
_CURVES: dict[str, tuple[Any, Any]] = {
    "discount": (Discount, LogLinearInterpolation),
    "zero yield": (ZeroYield, LinearInterpolation),
    "forward rate": (ForwardRate, BackwardFlatInterpolation),
}


def _indexes() -> tuple[list[Euribor], list[EuriborSwapIsdaFixA]]:
    ObservableSettings().evaluation_date = _TODAY
    curve = FlatForward.from_rate(Date.from_ymd(1, Month.January, 2015), 0.03, Actual365Fixed())
    deposits = [Euribor(Period(n, TimeUnit.Months), curve) for n in (3, 6)]
    swaps = [EuriborSwapIsdaFixA(Period(n, TimeUnit.Years), curve) for n in (2, 5)]
    i = 0
    for serial in range(_FIRST.serial_number(), _LAST.serial_number() + 1):
        d = Date(serial)
        if not TARGET().is_business_day(d):
            continue
        i += 1
        x, y = i % 7 - 3.0, i % 5 - 2.0
        deposits[0].add_fixing(d, 0.010 + 0.0002 * x)
        if d not in (_MISSING, _MISSING + 1):
            deposits[1].add_fixing(d, 0.012 + 0.0002 * y)
        swaps[0].add_fixing(d, 0.015 + 0.0001 * x + 0.0001 * y)
        swaps[1].add_fixing(d, -3.0 if d == _IMPOSSIBLE else 0.02 - 0.0001 * x + 0.0002 * y)
    return deposits, swaps


def _check_statistics(statistics: SequenceStatistics, expected: dict[str, Any]) -> None:
    assert statistics.samples() == expected["samples"]
    for a, e in zip(statistics.mean(), expected["mean"], strict=True):
        tolerance.tight(a, e)
    for row, expected_row in zip(statistics.covariance(), expected["covariance"], strict=True):
        for a, e in zip(row, expected_row, strict=True):
            tolerance.tight(float(a), e)


def _serials(dates: list[Date]) -> list[int]:
    return [d.serial_number() for d in dates]


@pytest.mark.parametrize("name", list(_CURVES))
def test_forward_rates_match_cpp(name: str) -> None:
    deposits, swaps = _indexes()
    traits, interpolator = _CURVES[name]
    statistics = SequenceStatistics()
    analysis = HistoricalForwardRatesAnalysisImpl(
        statistics,
        _FIRST,
        _LAST,
        Period(1, TimeUnit.Weeks),
        deposits[1],
        Period(6, TimeUnit.Months),
        Period(4, TimeUnit.Years),
        list(deposits),
        list(swaps),
        Actual365Fixed(),
        1.0e-12,
        interpolator,
        traits,
    )
    expected = _CASES[name]["expected"]
    assert _serials(analysis.skipped_dates()) == expected["skipped"]
    assert analysis.skipped_dates_error_message() == expected["skipped messages"]
    assert _serials(analysis.failed_dates()) == expected["failed"]
    assert analysis.failed_dates_error_message() == expected["failed messages"]
    assert [str(p) for p in analysis.fixing_periods()] == expected["periods"]
    settings = ObservableSettings()
    assert settings.evaluation_date == Date(expected["evaluation date"])
    assert settings.enforces_todays_historic_fixings == expected["enforces"]
    _check_statistics(statistics, expected)


def test_rates_match_cpp() -> None:
    deposits, swaps = _indexes()
    statistics = SequenceStatistics()
    analysis = HistoricalRatesAnalysis(
        statistics, _FIRST, _LAST, Period(2, TimeUnit.Days), [deposits[0], deposits[1], swaps[1]]
    )
    expected = _CASES["rates"]["expected"]
    assert _serials(analysis.skipped_dates()) == expected["skipped"]
    assert analysis.skipped_dates_error_message() == expected["skipped messages"]
    _check_statistics(statistics, expected)


def test_a_rate_of_zero() -> None:
    ObservableSettings().evaluation_date = _TODAY
    index = Euribor(Period(1, TimeUnit.Years))
    for i in range(8):
        if TARGET().is_business_day(_FIRST + i):
            index.add_fixing(_FIRST + i, 0.0 if i == 1 else 0.01)
    statistics = SequenceStatistics()
    HistoricalRatesAnalysis(statistics, _FIRST, _FIRST + 4, Period(1, TimeUnit.Days), [index])
    expected = _CASES["a rate of zero"]["expected"]
    assert statistics.samples() == expected["samples"]
    assert statistics.min() == expected["min"]
    assert expected["max"] == [None]
    assert statistics.max() == [math.inf]
