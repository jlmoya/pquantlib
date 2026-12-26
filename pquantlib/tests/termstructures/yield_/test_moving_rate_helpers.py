"""Deposit, FRA, swap and FX-swap rate helpers while the evaluation date moves, against C++.

C++ probe: migration-harness/cpp/probes/v143_ts_movinghelpers/probe.cpp. Each helper is built once and then asked again
on later evaluation dates, each time on a new curve.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor3M, Euribor6M
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.fx_swap_rate_helper import FxSwapRateHelper
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE: dict[str, dict[str, Any]] = load("v143/ts/movinghelpers")
_STAGES = {
    "17jan": Date.from_ymd(17, Month.January, 2024),
    "20jan": Date.from_ymd(20, Month.January, 2024),
    "28mar": Date.from_ymd(28, Month.March, 2024),
    "30apr": Date.from_ymd(30, Month.April, 2024),
    "after_fixing": Date.from_ymd(30, Month.April, 2024),
}
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_BOND = Thirty360(Convention.BondBasis)
_US = UnitedStates(UnitedStates.Market.Settlement)

type _Helper = DepositRateHelper | FraRateHelper | SwapRateHelper | FxSwapRateHelper


class _Counter:
    def __init__(self) -> None:
        self.n = 0

    def update(self) -> None:
        self.n += 1


def _date(day: int, month: Month, year: int) -> Date:
    return Date.from_ymd(day, month, year)


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _discount() -> FlatForward:
    return FlatForward.from_rate(_date(1, Month.January, 2024), 0.025, Actual365Fixed())


def _fra(start: dict[str, Any], **more: Any) -> FraRateHelper:
    conventions: dict[str, Any] = {
        "fixing_days": 2,
        "calendar": TARGET(),
        "convention": _MODIFIED,
        "end_of_month": True,
        "day_counter": Actual360(),
    }
    return FraRateHelper(0.03, **start, **conventions, **more)


def _fx_swap(end_of_month: bool, base_is_collateral: bool, trading_calendar: UnitedStates | None) -> FxSwapRateHelper:
    return FxSwapRateHelper(
        SimpleQuote(0.01),
        SimpleQuote(1.1),
        _months(3),
        2,
        TARGET(),
        _MODIFIED,
        end_of_month,
        base_is_collateral,
        _discount(),
        trading_calendar,
    )


_FRA_DATES: dict[str, Any] = {
    "start_date": _date(15, Month.May, 2024),
    "end_date": _date(16, Month.August, 2024),
}

_BUILDERS: dict[str, Callable[[], _Helper]] = {
    "deposit_tenor": lambda: DepositRateHelper(0.03, _months(3), 2, TARGET(), _MODIFIED, True, Actual360()),
    "deposit_index": lambda: DepositRateHelper(0.03, ibor_index=Euribor6M()),
    "deposit_fixing_date": lambda: DepositRateHelper(
        0.03, ibor_index=Euribor6M(), fixing_date=_date(22, Month.February, 2024)
    ),
    "fra_months": lambda: _fra({"months_to_start": 3, "months_to_end": 9}),
    "fra_index": lambda: FraRateHelper(0.03, 1, ibor_index=Euribor3M()),
    "fra_index_maturity": lambda: FraRateHelper(
        0.03, period_to_start=_months(4), ibor_index=Euribor3M(), pillar=PillarChoice.MaturityDate
    ),
    "fra_par": lambda: _fra({"months_to_start": 3, "months_to_end": 6}, use_indexed_coupon=False),
    "fra_period": lambda: _fra({"period_to_start": _years(1), "length_in_months": 3}),
    "fra_imm": lambda: FraRateHelper(0.03, imm_offset_start=1, imm_offset_end=2, ibor_index=Euribor3M()),
    "fra_dates": lambda: FraRateHelper(0.03, ibor_index=Euribor3M(), **_FRA_DATES),
    "fra_dates_custom": lambda: FraRateHelper(
        0.03,
        ibor_index=Euribor3M(),
        pillar=PillarChoice.CustomDate,
        custom_pillar_date=_date(1, Month.August, 2024),
        use_indexed_coupon=False,
        **_FRA_DATES,
    ),
    "swap": lambda: SwapRateHelper(
        0.03, _years(5), TARGET(), Frequency.Annual, BusinessDayConvention.Unadjusted, _BOND, Euribor6M()
    ),
    "swap_all": lambda: SwapRateHelper(
        0.03,
        _years(3),
        _US,
        Frequency.Semiannual,
        BusinessDayConvention.Following,
        Actual360(),
        Euribor3M(),
        spread=SimpleQuote(0.001),
        fwd_start=_months(3),
        discount_curve=_discount(),
        settlement_days=3,
        pillar=PillarChoice.MaturityDate,
        end_of_month=True,
        use_indexed_coupons=False,
        float_convention=BusinessDayConvention.Preceding,
        coupon_pricer=BlackIborCouponPricer(),
    ),
    "swap_index": lambda: SwapRateHelper(
        0.03,
        swap_index=EuriborSwapIsdaFixA(_years(4)),
        spread=SimpleQuote(0.001),
        fwd_start=_months(1),
        discount_curve=_discount(),
    ),
    "swap_dates": lambda: SwapRateHelper(
        0.03,
        None,
        TARGET(),
        Frequency.Annual,
        _MODIFIED,
        _BOND,
        Euribor6M(),
        spread=SimpleQuote(0.001),
        start_date=_date(10, Month.April, 2024),
        end_date=_date(10, Month.April, 2027),
    ),
    "swap_dates_custom": lambda: SwapRateHelper(
        0.03,
        None,
        TARGET(),
        Frequency.Annual,
        _MODIFIED,
        _BOND,
        Euribor6M(),
        discount_curve=_discount(),
        pillar=PillarChoice.CustomDate,
        custom_pillar_date=_date(10, Month.June, 2025),
        start_date=_date(10, Month.June, 2024),
        end_date=_date(10, Month.June, 2026),
    ),
    "fx_swap": lambda: _fx_swap(False, True, None),
    "fx_swap_trading": lambda: _fx_swap(True, False, _US),
    "fx_swap_dates": lambda: FxSwapRateHelper.from_dates(
        SimpleQuote(0.01),
        SimpleQuote(1.1),
        _date(2, Month.May, 2024),
        _date(2, Month.September, 2024),
        True,
        _discount(),
    ),
}


def _implied_quote(helper: _Helper) -> float | str:
    try:
        return helper.implied_quote()
    except LibraryException as e:
        return f"error: {e}"


def test_every_helper_of_the_probe_is_built_here() -> None:
    assert set(_REFERENCE) == {*_STAGES, "refused"}
    for stage in _STAGES:
        assert set(_REFERENCE[stage]) == set(_BUILDERS)


@pytest.mark.parametrize("name", _BUILDERS)
def test_a_helper_follows_the_evaluation_date(name: str) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _STAGES["17jan"]
    helper = _BUILDERS[name]()
    counter = _Counter()
    helper.register_with(counter)
    for stage, today in _STAGES.items():
        if stage == "after_fixing":
            Euribor6M().add_fixing(_date(8, Month.April, 2024), 0.035)
        elif stage != "17jan":
            settings.evaluation_date = today
        expected = _REFERENCE[stage][name]
        assert (counter.n > 0) == expected["notified"], stage
        counter.n = 0

        dates = [
            helper.earliest_date(),
            helper.maturity_date(),
            helper.latest_relevant_date(),
            helper.pillar_date(),
            helper.latest_date(),
        ]
        assert [d.serial_number() for d in dates] == expected["dates"], stage

        nodes = [today, today + _years(1), today + _years(10)]
        curve = InterpolatedZeroCurve(nodes, [0.02, 0.03, 0.04], Actual365Fixed())
        helper.set_term_structure(curve)
        implied = _implied_quote(helper)
        if isinstance(expected["implied_quote"], str):
            assert implied == expected["implied_quote"], stage
        else:
            assert isinstance(implied, float), (stage, implied)
            tolerance.tight(implied, expected["implied_quote"])


_REFUSED: dict[str, Callable[[], _Helper]] = {
    "fra_months": lambda: _fra({"months_to_start": 3, "months_to_end": 3}),
    "fra_pillar_early": lambda: FraRateHelper(
        0.03,
        3,
        ibor_index=Euribor3M(),
        pillar=PillarChoice.CustomDate,
        custom_pillar_date=_date(2, Month.May, 2024),
    ),
    "fra_pillar_late": lambda: FraRateHelper(
        0.03,
        3,
        ibor_index=Euribor3M(),
        pillar=PillarChoice.CustomDate,
        custom_pillar_date=_date(2, Month.December, 2024),
    ),
    "swap_once": lambda: SwapRateHelper(
        0.03,
        None,
        TARGET(),
        Frequency.Once,
        _MODIFIED,
        _BOND,
        Euribor6M(),
        start_date=_date(10, Month.April, 2024),
        end_date=_date(10, Month.April, 2027),
    ),
    "swap_pillar_late": lambda: SwapRateHelper(
        0.03,
        _years(1),
        TARGET(),
        Frequency.Annual,
        BusinessDayConvention.Unadjusted,
        _BOND,
        Euribor6M(),
        pillar=PillarChoice.CustomDate,
        custom_pillar_date=_date(2, Month.December, 2026),
    ),
}


@pytest.mark.parametrize("name", _REFUSED)
def test_what_is_refused(name: str) -> None:
    ObservableSettings().evaluation_date = _STAGES["30apr"]
    assert set(_REFERENCE["refused"]) == set(_REFUSED)
    with pytest.raises(LibraryException) as error:
        _REFUSED[name]()
    assert f"error: {error.value}" == _REFERENCE["refused"][name]


@pytest.mark.parametrize("offset", [-730, 7])
def test_dated_swap_quote_at_zero_and_nonzero_fixed_leg_bps(offset: int) -> None:
    today = Date.from_ymd(29, Month.January, 2025)
    ObservableSettings().evaluation_date = today
    start = today + offset
    helper = SwapRateHelper(
        0.04, None, TARGET(), Frequency.Annual, _MODIFIED, Actual365Fixed(), Euribor3M(),
        start_date=start, end_date=start + 365,
    )
    helper.set_term_structure(FlatForward(today, 0.03, Actual365Fixed()))
    quote = helper.implied_quote()
    if offset < 0:
        assert helper.swap().fixed_leg_bps() == 0.0
        assert math.isnan(quote)
    else:
        tolerance.tight(helper.swap().fixed_leg_bps(), -9.6988735560949024e-05)
        tolerance.tight(quote, 0.03045453395351699)
