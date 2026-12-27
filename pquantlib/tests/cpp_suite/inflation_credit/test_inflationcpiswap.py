"""A swap on a consumer price index against its curve, a zero-coupon inflation swap and a bond on the index.

``testZeroBpsFairRateAndSpread`` and ``testExpiredSwapFairRateAndSpread`` are in
``tests/instruments/test_cpi_swap_cpp.py``, with the market of all the cases.

# C++ parity: test-suite/inflationcpiswap.cpp:244-488 (v1.44.1).
"""

from __future__ import annotations

import math
from typing import cast

import pytest

from pquantlib.cashflows.cpi_coupon import CPICoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.ibor.gbp_libor import GBPLibor
from pquantlib.indexes.inflation.cpi import CPI, lagged_fixing
from pquantlib.instruments.bonds.cpi_bond import CPIBond
from pquantlib.instruments.cpi_swap import CPISwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.protocols import IborIndexProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date
from tests.instruments.test_cpi_swap_cpp import CommonVars

_MODIFIED = BusinessDayConvention.ModifiedFollowing
_NOMINAL = 1000000.0
_FIXED_RATE = 0.1
_BASE_CPI = 206.1  # it would be 206.13871 with interpolation
_CONTRACT_LAG = Period(3, TimeUnit.Months)
_FLOAT_FIXINGS = [0.06255, 0.05975, 0.0637, 0.018425, 0.0073438]
_CPI_FIXINGS = [211.4, 217.2, 211.4, 213.4]


def _schedule(convention: BusinessDayConvention) -> Schedule:
    return (
        MakeSchedule()
        .from_date(date(2, Month.October, 2007))
        .to(date(2, Month.October, 2052))
        .with_tenor(Period(6, TimeUnit.Months))
        .with_calendar(UnitedKingdom())
        .with_convention(convention)
        .backwards()
        .build()
    )


def _swap_with_coupons(market: CommonVars, subtract_inflation_nominal: bool) -> CPISwap:
    """The swap, after the fixings that its two legs need."""
    ibor = GBPLibor(Period(6, TimeUnit.Months), market.nominal_curve)
    float_schedule = _schedule(_MODIFIED)
    swap = CPISwap(
        type_=SwapType.Payer,
        nominal=_NOMINAL,
        subtract_inflation_nominal=subtract_inflation_nominal,
        spread=0.0,
        float_day_count=Actual365Fixed(),
        float_schedule=float_schedule,
        float_payment_roll=_MODIFIED,
        fixing_days=0,
        float_index=ibor,
        fixed_rate=_FIXED_RATE,
        base_cpi=_BASE_CPI,
        fixed_day_count=Actual365Fixed(),
        fixed_schedule=_schedule(BusinessDayConvention.Unadjusted),
        fixed_payment_roll=_MODIFIED,
        observation_lag=_CONTRACT_LAG,
        fixed_index=market.index,
        observation_interpolation=CPI.Flat,
    )
    for i, d in enumerate(float_schedule.dates):
        if d < market.today:
            ibor.add_fixing(d, _FLOAT_FIXINGS[i], True)
        coupon = swap.cpi_leg()[i]
        if isinstance(coupon, CPICoupon) and coupon.fixing_date() < market.today - Period(1, TimeUnit.Months):
            market.index.add_fixing(coupon.fixing_date(), _CPI_FIXINGS[i], True)
    swap.set_pricing_engine(DiscountingSwapEngine(market.nominal_curve))
    return swap


@pytest.mark.parametrize("at_par", [True, False])
def test_consistency(at_par: bool) -> None:
    """C++ runs it with the kind of coupons it was built for, and has a limit for each of them."""
    settings = IborCoupon.Settings()
    if at_par:
        settings.create_at_par_coupons()
    else:
        settings.create_indexed_coupons()
    market = CommonVars()
    swap = _swap_with_coupons(market, subtract_inflation_nominal=True)
    with Checks() as check:
        inflation_leg = 0.0
        coupons = 0
        for i, flow in enumerate(swap.leg(0)):
            if flow.date() > market.today:
                inflation_leg += flow.amount() * market.nominal_curve.discount(flow.date())
            if isinstance(flow, CPICoupon):
                coupons += 1
                rate = _FIXED_RATE * (flow.index_fixing() / _BASE_CPI)
                actual = flow.rate()
                check.that(abs(actual - rate) < 1e-8, "coupon", i, actual, rate)
        check.equal(coupons, 90, "coupons")
        leg_npv = swap.leg_npv(0)
        check.that(abs(inflation_leg - leg_npv) < 1e-5, "inflation leg", inflation_leg, leg_npv)
        ratio = swap.npv() / 4191797.54
        check.that(abs(1.0 - ratio) < (1e-5 if at_par else 3e-5), "stored value", ratio)


def test_zciisconsistency() -> None:
    market = CommonVars()
    calendar = UnitedKingdom()
    end = date(25, Month.November, 2059)
    lag = Period(2, TimeUnit.Months)
    quote = 0.03714
    zero_coupon_swap = ZeroCouponInflationSwap(
        type_=SwapType.Payer,
        nominal=_NOMINAL,
        start_date=market.today,
        maturity=end,
        fix_calendar=calendar,
        fix_convention=_MODIFIED,
        day_counter=ActualActual(ActualActualConvention.ISDA),
        fixed_rate=quote,
        index=market.index,
        observation_lag=lag,
        observation_interpolation=CPI.Flat,
    )
    engine = DiscountingSwapEngine(market.nominal_curve)
    zero_coupon_swap.set_pricing_engine(engine)

    only_end = Schedule([end], calendar=calendar, convention=_MODIFIED)
    no_day_counter = cast(DayCounter, None)
    swap = CPISwap(
        type_=SwapType.Payer,
        nominal=_NOMINAL * math.pow(1.0 + quote, 50),
        subtract_inflation_nominal=True,
        spread=0.0,
        float_day_count=no_day_counter,
        float_schedule=only_end,
        float_payment_roll=_MODIFIED,
        fixing_days=0,
        float_index=cast(IborIndexProtocol, None),
        fixed_rate=0.0,
        base_cpi=lagged_fixing(market.index, market.today, lag, CPI.Flat),
        fixed_day_count=no_day_counter,
        fixed_schedule=only_end,
        fixed_payment_roll=_MODIFIED,
        observation_lag=lag,
        fixed_index=market.index,
        observation_interpolation=CPI.Flat,
        inflation_nominal=_NOMINAL,
    )
    swap.set_pricing_engine(engine)
    with Checks() as check:
        zero_npv = zero_coupon_swap.npv()
        check.that(abs(zero_npv) < 1e-3, "zero-coupon inflation swap", zero_npv)
        cpi_npv = swap.npv()
        check.that(abs(cpi_npv) < 1e-3, "CPI swap", cpi_npv)
        for i in range(2):
            cpi_leg, zero_leg = swap.leg_npv(i), zero_coupon_swap.leg_npv(i)
            check.that(abs(cpi_leg - zero_leg) < 1e-3, "leg", i, cpi_leg, zero_leg)


def test_cpibondconsistency() -> None:
    market = CommonVars()
    swap = _swap_with_coupons(market, subtract_inflation_nominal=False)
    bond = CPIBond(
        1,
        _NOMINAL,
        _BASE_CPI,
        _CONTRACT_LAG,
        market.index,
        CPI.Flat,
        _schedule(BusinessDayConvention.Unadjusted),
        [_FIXED_RATE],
        Actual365Fixed(),
        _MODIFIED,
    )
    bond.set_pricing_engine(DiscountingBondEngine(market.nominal_curve))
    assert abs(bond.npv() - swap.leg_npv(0)) < 1e-5, (bond.npv(), swap.leg_npv(0))
