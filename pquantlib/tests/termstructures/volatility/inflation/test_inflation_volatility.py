"""The constant inflation volatilities, as in ``test-suite/inflationvolatility.cpp`` (v1.44.1)."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.inflation.constant_cpi_volatility import ConstantCPIVolatility
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import exact
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


@pytest.mark.parametrize("volatility_class", [ConstantCPIVolatility, ConstantYoYOptionletVolatility])
def test_constant_volatility_quote_is_observed(
    volatility_class: type[ConstantCPIVolatility] | type[ConstantYoYOptionletVolatility],
) -> None:
    quote = SimpleQuote(0.01)
    volatility = volatility_class(
        vol=quote,
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        day_counter=Actual365Fixed(),
        observation_lag=Period(3, TimeUnit.Months),
        frequency=Frequency.Monthly,
        index_is_interpolated=False,
    )
    flag = _Flag()
    volatility.register_with(flag)
    quote.set_value(0.02)
    assert flag.up
    exact(volatility.volatility_at_time(1.0, 0.02), 0.02)


def _values(surface: ConstantCPIVolatility | ConstantYoYOptionletVolatility) -> list[Any]:
    tenors = [
        Period(1, TimeUnit.Months), Period(18, TimeUnit.Months), Period(5, TimeUnit.Years), Period(-1, TimeUnit.Years),
    ]  # fmt: skip
    result: list[Any] = []
    for lag in (Period(-1, TimeUnit.Days), Period(2, TimeUnit.Months)):
        for tenor in tenors:
            date = surface.option_date_from_tenor(tenor)
            result.append(
                [
                    outcome(lambda d=date, g=lag: surface.volatility(d, 0.02, g)),
                    outcome(lambda p=tenor, g=lag: surface.volatility(p, 0.02, g)),
                    outcome(lambda d=date, g=lag: surface.total_variance(d, 0.02, g)),
                    outcome(lambda p=tenor, g=lag: surface.total_variance(p, 0.02, g)),
                ]
            )
    return result


@pytest.mark.parametrize(
    "case", load("java/termstructures/volatility/inflation/tenors")["cases"], ids=lambda c: c["name"]
)
def test_volatility_and_variance_for_a_date_and_for_a_tenor(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(16, Month.September, 2015)
    common: dict[str, Any] = {
        "settlement_days": 2,
        "calendar": TARGET(),
        "business_day_convention": BusinessDayConvention.ModifiedFollowing,
        "day_counter": Actual365Fixed(),
        "observation_lag": Period(3, TimeUnit.Months),
        "frequency": Frequency.Monthly,
        "index_is_interpolated": case["name"] == "interpolated",
    }
    cpi = ConstantCPIVolatility(vol=0.12, **common)
    yoy = ConstantYoYOptionletVolatility(vol=0.09, min_strike=-0.03, max_strike=0.05, **common)
    year = Period(1, TimeUnit.Years)
    check(
        {
            "cpi": _values(cpi),
            "yoy": _values(yoy),
            "high strike": outcome(lambda: yoy.volatility(year, 0.0625)),
            "high strike, extrapolated": outcome(lambda: yoy.volatility(year, 0.0625, extrapolate=True)),
        },
        case["expected"],
        case["name"],
    )
