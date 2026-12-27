"""Asset swaps on eight bonds, each as a specialized bond and as a bond made of its cash flows.

# C++ parity: test-suite/assetswap.cpp (v1.44.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cms_coupon import CmsLeg
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.fixed_rate_leg import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.instruments.asset_swap import AssetSwap
from pquantlib.instruments.bond import Bond
from pquantlib.instruments.bonds.cms_rate_bond import CmsRateBond
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.bond_functions import BondFunctions
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.conundrum_pricer import AnalyticHaganPricer, YieldCurveModel
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_FOLLOWING = BusinessDayConvention.Following
_MODIFIED_FOLLOWING = BusinessDayConvention.ModifiedFollowing
_UNADJUSTED = BusinessDayConvention.Unadjusted

_SETTLEMENT_DAYS = 3
_FIXING_DAYS = 2
_TOLERANCE = 1.0e-13


class _CommonVars:
    def __init__(self) -> None:
        self.face_amount = 100.0
        self.compounding = Compounding.Continuous
        self.spread = 0.0
        self.nonnull_spread = 0.003
        self.today = Date.from_ymd(24, Month.April, 2007)
        ObservableSettings().evaluation_date = self.today
        self.term_structure = flat_rate(0.05, Actual365Fixed(), self.today)

        self.ibor_index = Euribor(Period.from_frequency(Frequency.Semiannual), self.term_structure)
        self.ibor_index.add_fixing(Date.from_ymd(27, Month.March, 2007), 0.0402)
        self.ibor_index.add_fixing(Date.from_ymd(22, Month.March, 2007), 0.04013)
        self.swap_index = SwapIndex(
            "EuriborSwapIsdaFixA",
            Period(10, TimeUnit.Years),
            2,
            self.ibor_index.currency(),
            self.ibor_index.fixing_calendar(),
            Period.from_frequency(Frequency.Annual),
            _UNADJUSTED,
            self.ibor_index.day_counter(),
            self.ibor_index,
        )
        self.swap_index.add_fixing(Date.from_ymd(18, Month.August, 2006), 0.04158)
        self.swap_index.add_fixing(Date.from_ymd(4, Month.May, 2006), 0.04217)

        self.pricer = BlackIborCouponPricer()
        self.cms_pricer = AnalyticHaganPricer(
            ConstantSwaptionVolatility(
                reference_date=self.today,
                calendar=NullCalendar(),
                business_day_convention=_FOLLOWING,
                volatility=0.2,
                day_counter=Actual365Fixed(),
            ),
            YieldCurveModel.Standard,
            SimpleQuote(0.01),
        )
        self.bond_engine = DiscountingBondEngine(self.term_structure)
        self.swap_engine = DiscountingSwapEngine(self.term_structure)

    def asset_swap(self, bond: Bond, clean_price: float, spread: float, par: bool) -> AssetSwap:
        swap = AssetSwap(
            True, bond, clean_price, self.ibor_index, spread, Schedule([]), self.ibor_index.day_counter(), par
        )
        swap.set_pricing_engine(self.swap_engine)
        return swap


@dataclass(frozen=True)
class _BondData:
    """``price`` is the market price of June 2007, ``asw_price`` the one that the last case has."""

    kind: Literal["fixed", "floating", "cms", "zero"]
    start: Date
    maturity: Date
    price: float
    asw_price: float
    frequency: Frequency = Frequency.Annual
    rate: float = 0.0
    day_counter: DayCounter | None = None
    convention: BusinessDayConvention = _FOLLOWING
    spread: float = 0.0
    gearing: float = 1.0
    cap: float | None = None
    floor: float | None = None


_BONDS = {
    # maturity is not a business day
    "DE0001135275 DBR 4 01/04/37": _BondData(
        "fixed",
        Date.from_ymd(4, Month.January, 2005),
        Date.from_ymd(4, Month.January, 2037),
        89.22,
        91.832,
        rate=0.04,
        day_counter=ActualActual(ActualActualConvention.ISDA),
    ),
    "IT0006527060 IBRD 5 02/05/19": _BondData(
        "fixed",
        Date.from_ymd(5, Month.February, 2005),
        Date.from_ymd(5, Month.February, 2019),
        99.98,
        102.178,
        rate=0.05,
        day_counter=Thirty360(Thirty360Convention.BondBasis),
    ),
    # maturity is not a business day
    "IT0003543847 ISPIM 0 09/29/13": _BondData(
        "floating",
        Date.from_ymd(29, Month.September, 2003),
        Date.from_ymd(29, Month.September, 2013),
        101.64,
        101.33,
        frequency=Frequency.Semiannual,
        spread=0.0056,
    ),
    "XS0090566539 COE 0 09/24/18": _BondData(
        "floating",
        Date.from_ymd(24, Month.September, 2004),
        Date.from_ymd(24, Month.September, 2018),
        101.248,
        101.26,
        frequency=Frequency.Semiannual,
        convention=_MODIFIED_FOLLOWING,
        spread=0.0025,
    ),
    # maturity is not a business day
    "XS0228052402 CRDIT 0 8/22/20": _BondData(
        "cms",
        Date.from_ymd(22, Month.August, 2005),
        Date.from_ymd(22, Month.August, 2020),
        88.45,
        87.02,
        cap=0.055,
        floor=0.025,
    ),
    "XS0218766664 ISPIM 0 5/6/15": _BondData(
        "cms",
        Date.from_ymd(6, Month.May, 2005),
        Date.from_ymd(6, Month.May, 2015),
        94.08,
        94.35,
        gearing=0.84,
    ),
    # maturity is not a business day
    "DE0004771662 IBRD 0 12/20/15": _BondData(
        "zero", Date.from_ymd(19, Month.December, 1985), Date.from_ymd(20, Month.December, 2015), 70.436, 72.277
    ),
    "IT0001200390 ISPIM 0 02/17/28": _BondData(
        "zero", Date.from_ymd(17, Month.February, 1998), Date.from_ymd(17, Month.February, 2028), 35.160, 72.277
    ),
}

_each_bond = pytest.mark.parametrize("data", list(_BONDS.values()), ids=list(_BONDS))
_each_kind_of_coupon = pytest.mark.parametrize("at_par", [True, False], ids=["par coupons", "indexed coupons"])


def _set_par_coupons(at_par: bool) -> None:
    if at_par:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()


def _schedule(data: _BondData) -> Schedule:
    # the floater that pays on the modified following day is the only one with adjusted dates
    adjustment = _MODIFIED_FOLLOWING if data.convention == _MODIFIED_FOLLOWING else _UNADJUSTED
    return Schedule.from_rule(
        data.start,
        data.maturity,
        Period.from_frequency(data.frequency),
        TARGET(),
        adjustment,
        adjustment,
        DateGeneration.Backward,
        False,
    )


def _finish(common: _CommonVars, bond: Bond, data: _BondData) -> Bond:
    bond.set_pricing_engine(common.bond_engine)
    if data.kind == "floating":
        set_coupon_pricer(bond.cashflows(), common.pricer)
    elif data.kind == "cms":
        set_coupon_pricer(bond.cashflows(), common.cms_pricer)
    return bond


def _specialized_bond(common: _CommonVars, data: _BondData) -> Bond:
    """The bond as a ``FixedRateBond``, ``FloatingRateBond``, ``CmsRateBond`` or ``ZeroCouponBond``."""
    bond: Bond
    if data.kind == "fixed":
        assert data.day_counter is not None
        bond = FixedRateBond(
            _SETTLEMENT_DAYS,
            common.face_amount,
            _schedule(data),
            [data.rate],
            data.day_counter,
            data.convention,
            100.0,
            data.start,
        )
    elif data.kind == "floating":
        bond = FloatingRateBond(
            _SETTLEMENT_DAYS,
            common.face_amount,
            _schedule(data),
            common.ibor_index,
            Actual360(),
            data.convention,
            _FIXING_DAYS,
            [data.gearing],
            [data.spread],
            [],
            [],
            False,
            100.0,
            data.start,
        )
    elif data.kind == "cms":
        bond = CmsRateBond(
            _SETTLEMENT_DAYS,
            common.face_amount,
            _schedule(data),
            common.swap_index,
            Thirty360(Thirty360Convention.BondBasis),
            data.convention,
            _FIXING_DAYS,
            [data.gearing],
            [data.spread],
            [] if data.cap is None else [data.cap],
            [] if data.floor is None else [data.floor],
            False,
            100.0,
            data.start,
        )
    else:
        bond = ZeroCouponBond(
            _SETTLEMENT_DAYS, TARGET(), common.face_amount, data.maturity, data.convention, 100.0, data.start
        )
    return _finish(common, bond, data)


def _generic_bond(common: _CommonVars, data: _BondData) -> Bond:
    """The bond as a ``Bond`` from its leg and the redemption."""
    leg: list[CashFlow] = []
    if data.kind == "fixed":
        assert data.day_counter is not None
        leg += (
            FixedRateLeg(_schedule(data))
            .with_notionals(common.face_amount)
            .with_coupon_rates(data.rate, data.day_counter)
            .build()
        )
    elif data.kind == "floating":
        ibor_leg = (
            IborLeg(_schedule(data), common.ibor_index)
            .with_notionals(common.face_amount)
            .with_payment_day_counter(Actual360())
            .with_fixing_days(_FIXING_DAYS)
            .with_spreads(data.spread)
            .in_arrears(False)
        )
        if data.convention != _FOLLOWING:
            ibor_leg = ibor_leg.with_payment_adjustment(data.convention)
        leg += ibor_leg.build()
    elif data.kind == "cms":
        cms_leg = (
            CmsLeg(_schedule(data), common.swap_index)
            .with_notionals(common.face_amount)
            .with_payment_day_counter(Thirty360(Thirty360Convention.BondBasis))
            .with_fixing_days(_FIXING_DAYS)
            .in_arrears(False)
        )
        if data.gearing != 1.0:
            cms_leg = cms_leg.with_gearings(data.gearing)
        if data.cap is not None and data.floor is not None:
            cms_leg = cms_leg.with_caps(data.cap).with_floors(data.floor)
        leg += cms_leg.build()
    leg.append(SimpleCashFlow(100.0, TARGET().adjust(data.maturity, data.convention)))
    bond = Bond.with_face_amount(
        _SETTLEMENT_DAYS, TARGET(), common.face_amount, data.maturity, data.start, leg
    )
    return _finish(common, bond, data)


def test_consistency() -> None:
    """The fair price and the fair spread of a swap make it worth nothing."""
    common = _CommonVars()
    bond = _specialized_bond(common, _BONDS["DE0001135275 DBR 4 01/04/37"])
    bond_price = 95.0

    overnight = Estr(common.term_structure)
    overnight_schedule = Schedule.from_rule(
        bond.settlement_date(),
        bond.maturity_date(),
        Period(6, TimeUnit.Months),
        overnight.fixing_calendar(),
        overnight.business_day_convention(),
        overnight.business_day_convention(),
        DateGeneration.Backward,
        False,
    )
    on_today = DiscountingSwapEngine(common.term_structure, True, bond.settlement_date(), common.today)
    on_settlement = DiscountingSwapEngine(common.term_structure, True, bond.settlement_date(), bond.settlement_date())

    failures: list[str] = []

    def compare(what: str, calculated: float, expected: float, tolerance: float = _TOLERANCE) -> None:
        if not abs(calculated - expected) <= tolerance:
            failures.append(f"{what}: {calculated}, expected {expected}")

    def check(name: str, par: bool, index: IborIndex, schedule: Schedule, engines: list[DiscountingSwapEngine]) -> None:
        def make(price: float, spread: float, engine: DiscountingSwapEngine) -> AssetSwap:
            swap = AssetSwap(True, bond, price, index, spread, schedule, index.day_counter(), par)
            swap.set_pricing_engine(engine)
            return swap

        swap = make(bond_price, common.spread, engines[0])
        fair_clean_price, fair_spread = swap.fair_clean_price(), swap.fair_spread()
        for i, engine in enumerate(engines):
            where = f"{name}, engine {i}"
            swap.set_pricing_engine(engine)
            # Only a change of NPV date can introduce rounding (assetswap.cpp:237-244,509-516, v1.44.1).
            tolerance = 0.0 if engine is engines[0] else _TOLERANCE
            compare(f"{where}: fair clean price", swap.fair_clean_price(), fair_clean_price, tolerance)
            compare(f"{where}: fair spread", swap.fair_spread(), fair_spread, tolerance)

            at_fair_price = make(fair_clean_price, common.spread, engine)
            compare(f"{where}: NPV at the fair clean price", at_fair_price.npv(), 0.0)
            compare(f"{where}: fair clean price at itself", at_fair_price.fair_clean_price(), fair_clean_price)
            compare(f"{where}: fair spread at the fair clean price", at_fair_price.fair_spread(), common.spread)

            at_fair_spread = make(bond_price, fair_spread, engine)
            compare(f"{where}: NPV at the fair spread", at_fair_spread.npv(), 0.0)
            compare(f"{where}: fair clean price at the fair spread", at_fair_spread.fair_clean_price(), bond_price)
            compare(f"{where}: fair spread at itself", at_fair_spread.fair_spread(), fair_spread)

    for name, par in (("par", True), ("market", False)):
        check(f"{name} asset swap", par, common.ibor_index, Schedule([]), [on_today, on_settlement])
        check(f"{name} overnight asset swap", par, overnight, overnight_schedule, [on_today])
    assert failures == []


def _check_implied_value(common: _CommonVars, bond: Bond, at_par: bool) -> None:
    # Indexed coupons do not make the floating leg worth par, so the fair price is not quite the price of the bond.
    tolerance = 1.0e-13 if at_par else 1.0e-2
    price = bond.clean_price()
    asset_swap_price = common.asset_swap(bond, price, common.spread, par=True).fair_clean_price()
    assert abs(asset_swap_price - price) <= tolerance, (asset_swap_price, price)


def _check_current_coupon(bond: Bond, data: _BondData) -> None:
    if data is _BONDS["XS0090566539 COE 0 09/24/18"]:
        assert abs(bond.next_coupon_rate() - (0.04013 + 0.0025)) <= _TOLERANCE


@_each_kind_of_coupon
@_each_bond
def test_implied_value(data: _BondData, at_par: bool) -> None:
    """For the zero-coupon bonds C++ compares the numbers of the CMS bonds once more."""
    _set_par_coupons(at_par)
    common = _CommonVars()
    bond = _specialized_bond(common, data)
    _check_current_coupon(bond, data)
    _check_implied_value(common, bond, at_par)


def _check_market_spread(common: _CommonVars, bond: Bond, price: float, at_par: bool) -> None:
    full_price = price + bond.accrued_amount()
    par_spread = common.asset_swap(bond, price, common.spread, par=True).fair_spread()
    market_spread = common.asset_swap(bond, price, common.spread, par=False).fair_spread()
    tolerance = 1.0e-13 if at_par else 1.0e-4
    assert abs(market_spread - 100.0 * par_spread / full_price) <= tolerance, (market_spread, par_spread)


@_each_kind_of_coupon
@_each_bond
def test_market_asw_spread(data: _BondData, at_par: bool) -> None:
    _set_par_coupons(at_par)
    common = _CommonVars()
    _check_market_spread(common, _specialized_bond(common, data), data.price, at_par)


def _check_null_z_spread(common: _CommonVars, bond: Bond, data: _BondData) -> None:
    implied = bond.clean_price()
    clean = BondFunctions.clean_price_from_z_spread(
        bond, common.term_structure, common.spread, common.compounding, data.frequency, bond.settlement_date()
    )
    assert abs(implied - clean) <= _TOLERANCE, (implied, clean)


@_each_bond
def test_z_spread(data: _BondData) -> None:
    common = _CommonVars()
    _check_null_z_spread(common, _specialized_bond(common, data), data)


@_each_kind_of_coupon
@_each_bond
def test_generic_bond_implied(data: _BondData, at_par: bool) -> None:
    _set_par_coupons(at_par)
    common = _CommonVars()
    bond = _generic_bond(common, data)
    _check_current_coupon(bond, data)
    _check_implied_value(common, bond, at_par)


@_each_kind_of_coupon
@_each_bond
def test_masw_with_generic_bond(data: _BondData, at_par: bool) -> None:
    _set_par_coupons(at_par)
    common = _CommonVars()
    _check_market_spread(common, _generic_bond(common, data), data.price, at_par)


@_each_bond
def test_z_spread_with_generic_bond(data: _BondData) -> None:
    common = _CommonVars()
    _check_null_z_spread(common, _generic_bond(common, data), data)


@_each_bond
def test_specialized_bond_vs_generic_bond(data: _BondData) -> None:
    common = _CommonVars()
    generic, specialized = _generic_bond(common, data), _specialized_bond(common, data)
    clean, specialized_clean = generic.clean_price(), specialized.clean_price()
    assert abs(clean - specialized_clean) <= _TOLERANCE
    dirty = clean + generic.accrued_amount()
    specialized_dirty = specialized_clean + specialized.accrued_amount()
    assert abs(dirty - specialized_dirty) <= _TOLERANCE


@_each_bond
def test_specialized_bond_vs_generic_bond_using_asw(data: _BondData) -> None:
    common = _CommonVars()
    generic, specialized = _generic_bond(common, data), _specialized_bond(common, data)

    prices = [
        common.asset_swap(bond, bond.clean_price(), common.nonnull_spread, par=True).fair_clean_price()
        for bond in (generic, specialized)
    ]
    assert abs(prices[0] - prices[1]) <= _TOLERANCE

    spreads = [
        common.asset_swap(bond, data.asw_price, common.spread, par=True).fair_spread()
        for bond in (generic, specialized)
    ]
    assert abs(spreads[0] - spreads[1]) <= _TOLERANCE
