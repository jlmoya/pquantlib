"""Dates and implied quotes of deposit, FRA, futures and swap helpers, and the arguments they refuse, against C++.

Reference: ``migration-harness/cpp/probes/java/termstructures/yield/rate_helper_quotes_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.currencies.currency import Currency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_365_fixed import Convention as Actual365FixedConvention
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper, PillarChoice
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.futures_rate_helper import FuturesRateHelper
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.canada import Canada
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/termstructures/yield/rate/helper/quotes")["cases"]
}
_MATURITY, _RELEVANT = PillarChoice.MaturityDate, PillarChoice.LastRelevantDate
_CUSTOM = PillarChoice.CustomDate


def _date(day: int, month: int, year: int) -> Date:
    return Date.from_ymd(day, Month(month), year)


_TODAY, _PILLAR, _SWAP_PILLAR = _date(26, 6, 2015), _date(15, 11, 2015), _date(15, 11, 2016)
_LATE = _date(15, 1, 2030)


def _helper(name: str, euribor: Euribor) -> BootstrapHelper[Any]:
    rate, spread = SimpleQuote(0.02), SimpleQuote(0.003)
    act365, thirty360 = Actual365Fixed(), Thirty360(Convention.BondBasis)
    discount = FlatForward.from_rate(_TODAY, 0.05, act365)
    modified, unadjusted = BusinessDayConvention.ModifiedFollowing, BusinessDayConvention.Unadjusted
    five_weeks, six_months = Period(5, TimeUnit.Weeks), Period(6, TimeUnit.Months)
    conventions: dict[str, Any] = {
        "fixing_days": 2, "calendar": TARGET(), "convention": modified, "end_of_month": True, "day_counter": act365,
    }

    def fra(**arguments: Any) -> FraRateHelper:
        return FraRateHelper(rate, ibor_index=euribor, **arguments)

    def fra_months(start: int, end: int, **arguments: Any) -> FraRateHelper:
        return FraRateHelper(rate, months_to_start=start, months_to_end=end, **conventions, **arguments)

    canadian = Actual365Fixed(Actual365FixedConvention.Canadian)

    def futures(**arguments: Any) -> FuturesRateHelper:
        return FuturesRateHelper(98.0, _date(16, 9, 2015), **arguments)

    def swap(frequency: Frequency = Frequency.Annual, **arguments: Any) -> SwapRateHelper:
        return SwapRateHelper(
            rate, Period(2, TimeUnit.Years), TARGET(), frequency, unadjusted, thirty360, euribor, **arguments
        )

    def dated(frequency: Frequency = Frequency.Annual, **arguments: Any) -> SwapRateHelper:
        return SwapRateHelper(
            rate, None, TARGET(), frequency, unadjusted, thirty360, euribor, spread=spread,
            start_date=_date(31, 7, 2015), end_date=_date(31, 7, 2018), **arguments,
        )

    def indexed(**arguments: Any) -> SwapRateHelper:
        return SwapRateHelper(rate, swap_index=EuriborSwapIsdaFixA(Period(3, TimeUnit.Years)), **arguments)

    helpers: dict[str, Callable[[], BootstrapHelper[Any]]] = {
        "deposit": lambda: DepositRateHelper(rate, ibor_index=euribor),
        "deposit_no_index": lambda: DepositRateHelper(rate, six_months, **conventions),
        "deposit_past_fixing": lambda: DepositRateHelper(rate, ibor_index=euribor, fixing_date=_date(10, 6, 2015)),
        "deposit_missing_fixing": lambda: DepositRateHelper(rate, ibor_index=euribor, fixing_date=_date(11, 6, 2015)),
        "fra": lambda: fra(months_to_start=3),
        "fra_maturity": lambda: fra(months_to_start=3, pillar=_MATURITY),
        "fra_par": lambda: fra(months_to_start=3, use_indexed_coupon=False),
        "fra_months": lambda: fra_months(3, 9),
        "fra_months_custom": lambda: fra_months(
            3, 9, pillar=_CUSTOM, custom_pillar_date=_PILLAR, use_indexed_coupon=False
        ),
        "fra_months_reversed": lambda: fra_months(9, 9),
        "fra_period": lambda: FraRateHelper(
            rate, period_to_start=five_weeks, length_in_months=6, **conventions, pillar=_MATURITY,
            use_indexed_coupon=False,
        ),
        "fra_period_index": lambda: fra(period_to_start=five_weeks, pillar=_CUSTOM, custom_pillar_date=_PILLAR),
        "fra_custom_too_early": lambda: fra(months_to_start=6, pillar=_CUSTOM, custom_pillar_date=_PILLAR),
        "fra_custom_too_late": lambda: fra(months_to_start=6, pillar=_CUSTOM, custom_pillar_date=_LATE),
        "fra_imm": lambda: fra(imm_offset_start=1, imm_offset_end=3),
        "fra_imm_maturity": lambda: fra(
            imm_offset_start=2, imm_offset_end=3, pillar=_MATURITY, use_indexed_coupon=False
        ),
        "fra_dates": lambda: fra(start_date=_date(17, 8, 2015), end_date=_date(15, 2, 2016)),
        "fra_past_fixing": lambda: fra(start_date=_date(12, 6, 2015), end_date=_date(14, 12, 2015)),
        "fra_missing_fixing": lambda: fra(start_date=_date(15, 6, 2015), end_date=_date(15, 12, 2015)),
        "futures_canadian_months": lambda: futures(
            length_in_months=3, calendar=TARGET(), convention=modified, end_of_month=True, day_counter=canadian
        ),
        "futures_canadian_dates": lambda: futures(
            ibor_end_date=_date(16, 12, 2015), day_counter=canadian, convexity_adjustment=0.001
        ),
        "futures_canadian_index": lambda: futures(
            ibor_index=IborIndex(
                "foo", Period(3, TimeUnit.Months), 2, Currency(), Canada(), modified, True, canadian
            )
        ),
        "swap": swap,
        "swap_spread_forward": lambda: swap(spread=spread, fwd_start=Period(3, TimeUnit.Months)),
        "swap_discount": lambda: swap(discount_curve=discount),
        "swap_settlement_days": lambda: swap(settlement_days=5),
        "swap_maturity": lambda: swap(pillar=_MATURITY),
        "swap_custom": lambda: swap(pillar=_CUSTOM, custom_pillar_date=_SWAP_PILLAR),
        "swap_custom_too_early": lambda: swap(pillar=_CUSTOM, custom_pillar_date=_TODAY),
        "swap_custom_too_late": lambda: swap(pillar=_CUSTOM, custom_pillar_date=_LATE),
        "swap_end_of_month": lambda: swap(end_of_month=True),
        "swap_indexed": lambda: swap(use_indexed_coupons=True),
        "swap_at_par": lambda: swap(use_indexed_coupons=False),
        "swap_float_convention": lambda: swap(
            fwd_start=Period(2, TimeUnit.Months), float_convention=BusinessDayConvention.Unadjusted
        ),
        "swap_once": lambda: swap(Frequency.Once),
        "dates": dated,
        "dates_all": lambda: dated(
            Frequency.Semiannual, discount_curve=discount, pillar=_CUSTOM, custom_pillar_date=_SWAP_PILLAR,
            end_of_month=True, use_indexed_coupons=True, float_convention=BusinessDayConvention.Following,
        ),
        "dates_once": lambda: dated(Frequency.Once),
        "swap_index": indexed,
        "swap_index_all": lambda: indexed(
            spread=spread, fwd_start=Period(1, TimeUnit.Months), discount_curve=discount, pillar=_CUSTOM,
            custom_pillar_date=_SWAP_PILLAR, end_of_month=True, use_indexed_coupons=True,
        ),
    }
    return helpers[name]()


@pytest.mark.parametrize("name", list(_CASES))
def test_against_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    euribor = Euribor(Period(6, TimeUnit.Months))
    euribor.add_fixing(_date(10, 6, 2015), 0.0123)
    curve = FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed())
    expected = _CASES[name]

    def on_the_curve() -> BootstrapHelper[Any]:
        helper = _helper(name, euribor)
        helper.set_term_structure(curve)
        helper.implied_quote()
        return helper

    if "throws" in expected:
        with pytest.raises(LibraryException) as refusal:
            on_the_curve()
        assert str(refusal.value) == expected["throws"]
        return
    helper = on_the_curve()
    dates = {
        "earliestDate": helper.earliest_date(),
        "maturityDate": helper.maturity_date(),
        "latestRelevantDate": helper.latest_relevant_date(),
        "pillarDate": helper.pillar_date(),
        "latestDate": helper.latest_date(),
    }
    assert {k: d.serial_number() for k, d in dates.items()} == {k: expected[k] for k in dates}
    tolerance.tight(helper.implied_quote(), expected["impliedQuote"])
