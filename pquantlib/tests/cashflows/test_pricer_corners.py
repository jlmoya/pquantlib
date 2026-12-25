"""Range accruals and options on a spread of swap rates, with and without volatility, against C++."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.cashflows.cms_spread_coupon import CmsSpreadCoupon
from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.cashflows.lognormal_cms_spread_pricer import LognormalCmsSpreadPricer
from pquantlib.cashflows.range_accrual import RangeAccrualFloatersCoupon, RangeAccrualPricerByBgm
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/cashflows/pricer/corners")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


def _curve() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())


def _range(given: dict[str, Any]) -> float:
    start, end = Date.from_ymd(16, Month.September, 2016), Date.from_ymd(16, Month.March, 2017)
    following = BusinessDayConvention.ModifiedFollowing
    observations = Schedule.from_rule(
        start, end, Period(1, TimeUnit.Months), TARGET(), following, following, DateGeneration.Forward, False
    )
    coupon = RangeAccrualFloatersCoupon(
        end, 100.0, Euribor6M(_curve()), start, end, 2, Actual360(), 1.0, 0.0, start, end, observations, 0.02, 0.04
    )
    smiles = [
        FlatSmileSection(
            volatility=given["volatility"], exercise_time=t, day_counter=Actual365Fixed(), atm_level=0.03
        )
        for t in (1.0, 1.5)
    ]
    coupon.set_pricer(RangeAccrualPricerByBgm(0.7, smiles[0], smiles[1], given["smile"], given["spread"]))
    return coupon.rate()


def _swap(years: int) -> SwapIndex:
    return SwapIndex(
        "Test",
        Period(years, TimeUnit.Years),
        2,
        EURCurrency(),
        TARGET(),
        Period(1, TimeUnit.Years),
        BusinessDayConvention.Unadjusted,
        Actual360(),
        Euribor6M(_curve()),
    )


def _spread(given: dict[str, Any]) -> float:
    surface = ConstantSwaptionVolatility(
        reference_date=_TODAY,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        volatility=given["volatility"],
        day_counter=Actual365Fixed(),
        volatility_type=VolatilityType.Normal if given["normal"] else VolatilityType.ShiftedLognormal,
    )
    pricer = LognormalCmsSpreadPricer(
        LinearTsrPricer(surface, SimpleQuote(0.01)), SimpleQuote(0.5), _curve(), 16
    )
    start, end = Date.from_ymd(16, Month.September, 2020), Date.from_ymd(16, Month.September, 2021)
    coupon = CmsSpreadCoupon(
        end, 1.0, start, end, 2, SwapSpreadIndex("Spread", _swap(10), _swap(2), 1.0, given["gearing"])
    )
    coupon.set_pricer(pricer)
    coupon.rate()
    return (pricer.caplet_rate if given["cap"] else pricer.floorlet_rate)(given["strike"])


@pytest.mark.parametrize("name", _CASES)
def test_rate(name: str) -> None:
    given, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    call: Callable[[dict[str, Any]], float] = _range if name.startswith("range") else _spread
    if isinstance(expected, str):
        with pytest.raises(LibraryException, match=f"^{re.escape(expected)}$"):
            call(given)
    else:
        tolerance.tight(call(given), expected)
