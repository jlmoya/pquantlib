"""Which changes reach an instrument, its cash flows and its value when its notification graph is simplified."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.cpi_coupon import CPICoupon
from pquantlib.cashflows.cpi_coupon_pricer import CPICouponPricer
from pquantlib.cashflows.digital_ibor_coupon import DigitalIborCoupon
from pquantlib.cashflows.equity_cashflow import EquityCashFlow
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
from pquantlib.cashflows.yoy_inflation_coupon_pricer import YoYInflationCouponPricer
from pquantlib.cashflows.zero_inflation_cashflow import ZeroInflationCashFlow
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor3M, Euribor6M
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.indexes.interest_rate_index import InterestRateIndex
from pquantlib.instruments.bond import Bond
from pquantlib.instruments.simplify_notification_graph import (
    simplify_leg_notifications,
    simplify_notification_graph,
)
from pquantlib.instruments.swap import Swap
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.position import PositionType
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.multiple_resets_swap_rate_helper import MultipleResetsSwapRateHelper
from pquantlib.termstructures.yield_.ois_rate_helper import OISRateHelper
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check

_CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/instruments/simplify/notification/graph")["cases"]
}
_DC: Final = Actual365Fixed()
_TODAY: Final = Date.from_ymd(18, Month.September, 2015)
_FIXING: Final = Date.from_ymd(17, Month.September, 2015)
_START: Final = Date.from_ymd(21, Month.September, 2015)
_MIDDLE: Final = Date.from_ymd(21, Month.March, 2016)
_END: Final = Date.from_ymd(21, Month.September, 2016)
_YEAR_START: Final = Date.from_ymd(16, Month.March, 2014)
_YEAR_END: Final = Date.from_ymd(16, Month.March, 2015)
_CPI_BASE: Final = Date.from_ymd(1, Month.December, 2013)
_CPI_FIXING: Final = Date.from_ymd(1, Month.December, 2014)
_NOMINAL: Final = 100.0


class _Counter:
    def __init__(self) -> None:
        self.count = 0

    def update(self) -> None:
        self.count += 1


class _CountingSwap(Swap):
    updates = 0

    def update(self) -> None:
        self.updates += 1
        super().update()


class _CountingBond(Bond):
    updates = 0

    def update(self) -> None:
        self.updates += 1
        super().update()


def _flat(quote: SimpleQuote) -> FlatForward:
    return FlatForward(_TODAY, quote, _DC)


class _Market:
    def __init__(self) -> None:
        self.rate, self.discount_rate = SimpleQuote(0.03), SimpleQuote(0.02)
        self.vol, self.spot = SimpleQuote(0.2), SimpleQuote(110.0)
        self.discount = _flat(self.discount_rate)
        self.euribor = Euribor6M(_flat(self.rate))
        self.rpi = UKRPI()
        self.equity = EquityIndex("eqIndex", TARGET(), EURCurrency(), _flat(self.rate), None, self.spot)
        self.euribor.add_fixing(_FIXING, 0.05, True)
        self.rpi.add_fixing(_CPI_BASE, 250.0, True)
        self.rpi.add_fixing(_CPI_FIXING, 255.0, True)
        self.equity.add_fixing(_FIXING, 100.0, True)
        self.floating: list[CashFlow] = [
            self._ibor(_START, _MIDDLE),
            CappedFlooredCoupon(self._ibor(_MIDDLE, _END), 0.031),
            DigitalIborCoupon(self._ibor(_MIDDLE, _END), 0.035, PositionType.Long, False, 0.01, 0.02),
        ]
        volatility = ConstantOptionletVolatility(
            reference_date=_TODAY, calendar=TARGET(), day_counter=_DC, volatility=self.vol,
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
        )
        set_coupon_pricer(self.floating, BlackIborCouponPricer(volatility))
        lag, flat = Period(3, TimeUnit.Months), InterpolationType.Flat
        yoy = YoYInflationCoupon(
            _END, _NOMINAL, _YEAR_START, _YEAR_END, 0, YoYInflationIndex.from_underlying(self.rpi), lag, flat, _DC
        )
        yoy.set_pricer(YoYInflationCouponPricer())
        cpi = CPICoupon(_END, _NOMINAL, _YEAR_START, _YEAR_END, self.rpi, lag, flat, _DC, 0.02, base_cpi=250.0)
        self.cpi_pricer = CPICouponPricer()
        cpi.set_pricer(self.cpi_pricer)
        fixed = InterestRate(0.03, _DC, Compounding.Simple, Frequency.Annual)
        self.others: list[CashFlow] = [
            FixedRateCoupon(_END, _NOMINAL, fixed, _START, _END),
            yoy,
            cpi,
            ZeroInflationCashFlow(_NOMINAL, self.rpi, flat, _YEAR_START, _YEAR_END, lag, _END),
            EquityCashFlow(_NOMINAL, self.equity, _FIXING, _MIDDLE, _END),
        ]

    def _ibor(self, start: Date, end: Date) -> IborCoupon:
        return IborCoupon(end, _NOMINAL, start, end, 2, self.euribor)

    def change(self, name: str) -> None:
        settings = ObservableSettings()
        changes: dict[str, Callable[[], object]] = {
            "curve": lambda: self.rate.set_value(0.04),
            "discount": lambda: self.discount_rate.set_value(0.03),
            "volatility": lambda: self.vol.set_value(0.3),
            "spot": lambda: self.spot.set_value(120.0),
            "Euribor fixing": lambda: self.euribor.add_fixing(_FIXING, 0.06, True),
            "inflation fixing": lambda: self.rpi.add_fixing(_CPI_FIXING, 256.0, True),
            "pricer": self.cpi_pricer.update,
            "evaluation date": lambda: setattr(settings, "evaluation_date", _TODAY + 4),
        }
        changes[name]()


def _seen(market: _Market, instrument: _CountingSwap | _CountingBond, change: str) -> dict[str, Any]:
    result: dict[str, Any] = {"before": instrument.npv()}
    counter = _Counter()
    instrument.register_with(counter)
    instrument.updates = 0
    market.change(change)
    result["updates"], result["observer"] = instrument.updates, counter.count
    result["calculated"] = [
        instrument.is_calculated(), *(flow.is_calculated() for flow in [*market.floating, *market.others])
    ]
    result["after"] = instrument.npv()
    instrument.deep_update()
    result["after a deep update"] = instrument.npv()
    return result


@pytest.mark.parametrize("name", [name for name in _CASES if name.startswith("swap/")])
def test_swap(name: str) -> None:
    for how, expected in _CASES[name].items():
        ObservableSettings().evaluation_date = _TODAY
        market = _Market()
        swap = _CountingSwap.from_legs(market.floating, market.others)
        assert isinstance(swap, _CountingSwap)
        swap.set_pricing_engine(DiscountingSwapEngine(market.discount))
        if how == "one leg":
            simplify_leg_notifications(swap, market.others, True)
        elif how != "as it is":
            simplify_notification_graph(swap, how == "coupons unregistered")
        check(_seen(market, swap, name.split("/")[1]), expected, how)


@pytest.mark.parametrize("name", [name for name in _CASES if name.startswith("bond/")])
def test_bond(name: str) -> None:
    for how, expected in _CASES[name].items():
        ObservableSettings().evaluation_date = _TODAY
        market = _Market()
        bond = _CountingBond(0, TARGET(), None, [*market.floating, *market.others])
        bond.set_pricing_engine(DiscountingBondEngine(market.discount))
        if how != "as it is":
            simplify_notification_graph(bond, how == "coupons unregistered")
        check(_seen(market, bond, name.split("/")[1]), expected, how)


@pytest.mark.parametrize("name", [name for name in _CASES if name.startswith("helper/")])
def test_the_coupons_of_a_rate_helper_observe_nothing(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    two_years = Period(2, TimeUnit.Years)
    for change, expected in _CASES[name].items():
        IndexManager().clear_histories()
        discount_rate, quote = SimpleQuote(0.02), SimpleQuote(0.03)
        discount = _flat(discount_rate)
        index: InterestRateIndex
        helper: SwapRateHelper | OISRateHelper | MultipleResetsSwapRateHelper
        if name == "helper/swap":
            index = Euribor6M()
            helper = SwapRateHelper(
                quote, two_years, TARGET(), Frequency.Annual, BusinessDayConvention.Unadjusted, _DC, index,
                discount_curve=discount,
            )
        elif name == "helper/overnight swap":
            index = Eonia()
            helper = OISRateHelper(0, two_years, quote, index, discount)
        else:
            index = Euribor3M()
            helper = MultipleResetsSwapRateHelper(2, two_years, quote, index, 2, discount)
        curve = _flat(SimpleQuote(0.03))
        helper.set_term_structure(curve)
        swap = helper.swap()

        def calculated(swap: Swap = swap) -> list[bool]:
            return [swap.is_calculated(), *(flow.is_calculated() for leg in swap.legs() for flow in leg)]

        seen: dict[str, Any] = {"before": swap.npv(), "calculated before": calculated()}
        counter = _Counter()
        swap.register_with(counter)
        if change == "discount":
            discount_rate.set_value(0.03)
        else:
            index.add_fixing(_TODAY, 0.06, True)
        seen |= {"observer": counter.count, "calculated": calculated(), "after": swap.npv()}
        swap.deep_update()
        seen |= {"after a deep update": swap.npv(), "implied quote": helper.implied_quote()}
        # The engine of the port observes the discount curve; in C++ its handle does not.
        others = ("observer", "calculated", "after") if change == "discount" else ()
        check(seen, {k: v for k, v in expected.items() if k not in others}, change)
