"""Indexed coupons, the lag on the notional exchanges and stub indices of the constant-notional cross-currency swaps.

C++ probe: migration-harness/cpp/probes/java/instruments/const_notional_cross_currency_options_probe.cpp.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.const_notional_cross_currency_basis_swap import ConstNotionalCrossCurrencyBasisSwap
from pquantlib.instruments.const_notional_cross_currency_fixed_vs_floating_swap import (
    ConstNotionalCrossCurrencyFixedVsFloatingSwap,
)
from pquantlib.instruments.const_notional_cross_currency_swap import ConstNotionalCrossCurrencySwap
from pquantlib.instruments.cross_currency_swap import CrossCurrencySwap
from pquantlib.instruments.swap import Leg, SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/instruments/const/notional/cross/currency/options")["cases"]
}
_TODAY = Date.from_ymd(28, Month.January, 2026)
_FOLLOWING, _MODIFIED = BusinessDayConvention.Following, BusinessDayConvention.ModifiedFollowing
_AMERICAN = UnitedStates(UnitedStates.Market.GovernmentBond)


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _curve(*rates: float) -> InterpolatedZeroCurve:
    dates = [_TODAY, _TODAY + Period(3, TimeUnit.Years), _TODAY + Period(40, TimeUnit.Years)]
    return InterpolatedZeroCurve(dates, list(rates), Actual365Fixed())


def _schedule(calendar: Calendar) -> Schedule:
    """The first period has two months."""
    start, end = Date.from_ymd(30, Month.January, 2026), Date.from_ymd(29, Month.September, 2027)
    tenor = Period(3, TimeUnit.Months)
    return Schedule.from_rule(start, end, tenor, calendar, _MODIFIED, _FOLLOWING, DateGeneration.Backward, False)


class _Market:
    def __init__(self) -> None:
        self.eur, self.usd = _curve(0.010, 0.025, 0.040), _curve(0.030, 0.035, 0.045)
        self.engine = DiscountingConstNotionalCrossCurrencySwapEngine(
            USDCurrency(), self.usd, EURCurrency(), self.eur, SimpleQuote(1.17)
        )

    def index(self, months: int, american: bool) -> IborIndex:
        tenor = Period(months, TimeUnit.Months)
        return USDLibor(tenor, self.usd) if american else Euribor(tenor, self.eur)

    def selection(self, kind: str, american: bool) -> StubIndexSelection:
        if kind == "none":
            return StubIndexSelection()
        conventions = StubIndexSelection.Convention
        return StubIndexSelection(
            conventions.ClosestIndex if kind == "closest" else conventions.Interpolated,
            [self.index(1, american), self.index(3, american)],
        )

    def basis(
        self, use_indexed_coupons: bool | None, lag_on_exchanges: bool, pay_stub: str, rec_stub: str
    ) -> ConstNotionalCrossCurrencyBasisSwap:
        swap = ConstNotionalCrossCurrencyBasisSwap(
            100.0, EURCurrency(), _schedule(TARGET()), self.index(3, False), 0.0015, 1.1,
            117.0, USDCurrency(), _schedule(_AMERICAN), self.index(3, True), 0.0005, 1.0, 2, 3,
            use_indexed_coupons=use_indexed_coupons,
            payment_lag_on_notional_exchanges=lag_on_exchanges,
            pay_stub_index_selection=self.selection(pay_stub, False),
            rec_stub_index_selection=self.selection(rec_stub, True),
        )  # fmt: skip
        swap.set_pricing_engine(self.engine)
        return swap

    def fixed_float(
        self, payer: bool, use_indexed_coupons: bool | None, stub: str
    ) -> ConstNotionalCrossCurrencyFixedVsFloatingSwap:
        swap = ConstNotionalCrossCurrencyFixedVsFloatingSwap(
            SwapType.Payer if payer else SwapType.Receiver,
            100.0, EURCurrency(), _schedule(TARGET()), 0.022, Actual365Fixed(), _MODIFIED, 1, TARGET(),
            117.0, USDCurrency(), _schedule(_AMERICAN), self.index(3, True), 0.0005, _FOLLOWING, 4, _AMERICAN,
            use_indexed_coupons=use_indexed_coupons,
            float_stub_index_selection=self.selection(stub, True),
        )  # fmt: skip
        swap.set_pricing_engine(self.engine)
        return swap


def _check(swap: ConstNotionalCrossCurrencySwap, expected: dict[str, Any], fair: tuple[float, float]) -> None:
    tolerance.tight(swap.npv(), expected["npv"])
    for i, leg in enumerate(expected["legs"]):
        assert [cf.date().serial_number() for cf in swap.leg(i)] == [date for date, _ in leg["flows"]]
        for cf, (_, amount) in zip(swap.leg(i), leg["flows"], strict=True):
            tolerance.tight(cf.amount(), amount)
        tolerance.tight(swap.leg_npv(i), leg["npv"])
        tolerance.tight(swap.leg_bps(i), leg["bps"])
        npv, bps = swap.in_ccy_leg_npv(i), swap.in_ccy_leg_bps(i)
        assert npv is not None
        assert bps is not None
        tolerance.tight(npv, leg["npv_in_currency"])
        tolerance.tight(bps, leg["bps_in_currency"])
    for actual, value in zip(fair, expected["fair"], strict=True):
        tolerance.tight(actual, value)


@pytest.mark.parametrize("name", [name for name in _CASES if name.startswith("basis/")])
def test_basis_swap(name: str) -> None:
    swap = _Market().basis(**_CASES[name]["inputs"])
    _check(swap, _CASES[name]["expected"], (swap.fair_pay_spread(), swap.fair_rec_spread()))


@pytest.mark.parametrize("name", [name for name in _CASES if name.startswith("fixed_float/")])
def test_fixed_vs_floating_swap(name: str) -> None:
    swap = _Market().fixed_float(**_CASES[name]["inputs"])
    _check(swap, _CASES[name]["expected"], (swap.fair_rate(), swap.fair_spread()))


def test_stub_indices_need_indexed_coupons() -> None:
    market = _Market()
    refused = {
        "basis, par coupons on the pay leg": lambda: market.basis(False, False, "closest", "none"),
        "basis, par coupons by default": lambda: market.basis(None, False, "none", "interpolated"),
        "fixed_float, par coupons": lambda: market.fixed_float(True, False, "closest"),
    }
    assert {"error/" + name for name in refused} == {name for name in _CASES if name.startswith("error/")}
    for name, make in refused.items():
        with pytest.raises(LibraryException) as e:
            make().npv()
        assert str(e.value) == _CASES["error/" + name]["expected"]


def test_the_selections_are_kept() -> None:
    market = _Market()
    basis = market.basis(True, False, "closest", "none")
    assert basis.pay_stub_index_selection().convention() == StubIndexSelection.Convention.ClosestIndex
    assert len(basis.pay_stub_index_selection().indices()) == 2
    assert basis.rec_stub_index_selection().empty()
    assert len(market.fixed_float(True, True, "interpolated").float_stub_index_selection().indices()) == 2


def test_flows_of_the_same_date_keep_their_order() -> None:
    """# C++ parity: ``CrossCurrencySwap::sortLegByDate`` is a stable sort (crosscurrencyswap.cpp:147-150)."""
    first, second, third = (SimpleCashFlow(amount, _TODAY + days) for amount, days in ((1.0, 9), (2.0, 9), (3.0, 4)))
    leg: Leg = [first, second, third]
    CrossCurrencySwap.sort_leg_by_date(leg)
    assert leg == [third, first, second]
