"""The rates of the inflation curves with an observation lag, which C++ deprecates."""

from __future__ import annotations

from itertools import product
from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.inflation.seasonality import MultiplicativePriceSeasonality
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: Final[list[dict[str, Any]]] = load("java/termstructures/inflation/lagged/rates")["cases"]
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_DATES: Final = [Date.from_ymd(1, Month.June, year) for year in (2015, 2016, 2018, 2020)]
_RATES: Final = [0.01, 0.015, 0.022, 0.025]
_FACTORS: Final = [1.003, 1.001, 0.999, 1.002, 0.998, 1.004, 0.997, 1.0, 1.001, 0.996, 1.002, 0.997]


@pytest.fixture(autouse=True)
def _today() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


@pytest.mark.filterwarnings("ignore:Use the overload without a lag instead:DeprecationWarning")
@pytest.mark.parametrize(("quarterly", "seasonal"), list(product((False, True), repeat=2)))
def test_match_cpp(quarterly: bool, seasonal: bool) -> None:
    january = Date.from_ymd(1, Month.January, 2015)
    seasonality = MultiplicativePriceSeasonality(january, Frequency.Monthly, _FACTORS) if seasonal else None
    frequency = Frequency.Quarterly if quarterly else Frequency.Monthly
    zero = InterpolatedZeroInflationCurve(_TODAY, _DATES, _RATES, frequency, Actual365Fixed(), seasonality)
    yoy = InterpolatedYoYInflationCurve(_TODAY, _DATES, _RATES, frequency, Actual365Fixed(), seasonality)
    cases = [c for c in _CASES if (c["inputs"]["quarterly"], c["inputs"]["seasonal"]) == (quarterly, seasonal)]
    assert len(cases) == 72
    for case in cases:
        inputs = case["inputs"]
        d, linear, extrapolate = Date(inputs["date"]), inputs["linear"], inputs["extrapolate"]
        lag = Period(inputs["lag"], TimeUnit.Months if inputs["months"] else TimeUnit.Days)
        seen = {
            "zero": outcome(lambda: zero.zero_rate_with_lag(d, lag, linear, extrapolate)),  # noqa: B023  # pyright: ignore[reportDeprecated]
            "yoy": outcome(lambda: yoy.yoy_rate_with_lag(d, lag, linear, extrapolate)),  # noqa: B023  # pyright: ignore[reportDeprecated]
        }
        check(seen, case["expected"], case["name"])
        if not linear and inputs["lag"] == 0:
            check(outcome(lambda: zero.zero_rate(d, extrapolate)), case["expected"]["zero"], case["name"])  # noqa: B023
            check(outcome(lambda: yoy.yoy_rate(d, extrapolate)), case["expected"]["yoy"], case["name"])  # noqa: B023


def test_warn() -> None:
    curve = InterpolatedZeroInflationCurve(_TODAY, _DATES, _RATES, Frequency.Monthly, Actual365Fixed())
    with pytest.warns(DeprecationWarning, match="Use the overload without a lag instead"):
        curve.zero_rate_with_lag(_DATES[1], Period(3, TimeUnit.Months))  # pyright: ignore[reportDeprecated]
