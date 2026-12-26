"""The constant inflation volatilities, as in ``test-suite/inflationvolatility.cpp`` (v1.44.1)."""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.inflation.constant_cpi_volatility import ConstantCPIVolatility
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.testing.tolerance import exact
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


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
