"""Cross-currency swaps with constant notionals from two legs.

# C++ parity: test-suite/constnotionalcrosscurrencyswap.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.fixed_rate_leg import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import CHFCurrency, GBPCurrency, TRYCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.gbp_libor import GBPLibor
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.instruments.const_notional_cross_currency_swap import ConstNotionalCrossCurrencySwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.switzerland import Switzerland
from pquantlib.time.calendars.turkey import Turkey
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.swaps.cross_currency_curves import (
    chf_discount_curve,
    gbp_discount_curve,
    gbp_projection_curve,
    try_discount_curve,
    usd_discount_curve,
    usd_projection_curve,
)

_FOLLOWING = BusinessDayConvention.Following
_TOLERANCE = 0.01


class _CommonVars:
    def __init__(
        self, pay_calendar: Calendar, convention: BusinessDayConvention, rule: DateGeneration
    ) -> None:
        self.pay_calendar = pay_calendar
        self.today = Date.from_ymd(11, Month.September, 2018)
        ObservableSettings().evaluation_date = self.today
        self.start_date = pay_calendar.advance(self.today, 2, TimeUnit.Days)
        self.end_date = pay_calendar.advance(self.today, 5, TimeUnit.Years)
        self.rule = rule
        self.convention = convention
        self.dc = Actual365Fixed()

    def schedule(self, tenor: Period) -> Schedule:
        return Schedule.from_rule(
            self.start_date,
            self.end_date,
            tenor,
            self.pay_calendar,
            self.convention,
            self.convention,
            self.rule,
            False,
        )


def _with_notional_exchanges(leg: list[CashFlow], nominal: float, first: Date) -> list[CashFlow]:
    return [SimpleCashFlow(-nominal, first), *leg, SimpleCashFlow(nominal, leg[-1].date())]


def _make_fix_fix_swap(leg1_nominal: float, spot_fx: float) -> ConstNotionalCrossCurrencySwap:
    pay_calendar = JointCalendar([UnitedStates(UnitedStates.Market.Settlement), Switzerland()])
    common = _CommonVars(pay_calendar, _FOLLOWING, DateGeneration.Forward)
    schedule = common.schedule(Period(3, TimeUnit.Months))
    first = pay_calendar.adjust(schedule.dates[0], common.convention)

    def leg(nominal: float, rate: float) -> list[CashFlow]:
        coupons = (
            FixedRateLeg(schedule)
            .with_notionals(nominal)
            .with_coupon_rates(rate, common.dc)
            .with_payment_adjustment(common.convention)
            .with_payment_calendar(pay_calendar)
            .build()
        )
        return _with_notional_exchanges(list(coupons), nominal, first)

    return ConstNotionalCrossCurrencySwap.from_legs_and_currencies(
        leg(leg1_nominal, 0.0575), USDCurrency(), leg(leg1_nominal * spot_fx, 0.0201), CHFCurrency()
    )


def _make_fix_float_swap(leg1_nominal: float, spot_fx: float) -> ConstNotionalCrossCurrencySwap:
    pay_calendar = JointCalendar([UnitedStates(UnitedStates.Market.Settlement), UnitedKingdom(), Turkey()])
    common = _CommonVars(pay_calendar, BusinessDayConvention.ModifiedFollowing, DateGeneration.Backward)
    float_schedule = common.schedule(Period(3, TimeUnit.Months))
    fix_schedule = common.schedule(Period(1, TimeUnit.Years))

    try_nominal = leg1_nominal * spot_fx
    try_coupons = (
        FixedRateLeg(fix_schedule)
        .with_notionals(try_nominal)
        .with_coupon_rates(0.249, common.dc)
        .with_payment_adjustment(_FOLLOWING)
        .with_payment_calendar(pay_calendar)
        .build()
    )
    usd_coupons = (
        IborLeg(float_schedule, USDLibor(Period(3, TimeUnit.Months), usd_projection_curve()))
        .with_notionals(leg1_nominal)
        .with_payment_adjustment(_FOLLOWING)
        .with_payment_calendar(pay_calendar)
        .build()
    )
    return ConstNotionalCrossCurrencySwap.from_legs_and_currencies(
        _with_notional_exchanges(
            list(try_coupons), try_nominal, pay_calendar.adjust(fix_schedule.dates[0], common.convention)
        ),
        TRYCurrency(),
        _with_notional_exchanges(
            list(usd_coupons), leg1_nominal, pay_calendar.adjust(float_schedule.dates[0], common.convention)
        ),
        USDCurrency(),
    )


def _make_float_float_swap(leg1_nominal: float, spot_fx: float) -> ConstNotionalCrossCurrencySwap:
    pay_calendar = JointCalendar([UnitedStates(UnitedStates.Market.Settlement), UnitedKingdom()])
    common = _CommonVars(pay_calendar, _FOLLOWING, DateGeneration.Forward)
    schedule = common.schedule(Period(3, TimeUnit.Months))
    first = pay_calendar.adjust(schedule.dates[0])

    def leg(nominal: float, index: USDLibor | GBPLibor) -> list[CashFlow]:
        coupons = (
            IborLeg(schedule, index)
            .with_notionals(nominal)
            .with_payment_adjustment(common.convention)
            .with_payment_calendar(pay_calendar)
            .build()
        )
        return _with_notional_exchanges(list(coupons), nominal, first)

    return ConstNotionalCrossCurrencySwap.from_legs_and_currencies(
        leg(leg1_nominal, USDLibor(Period(3, TimeUnit.Months), usd_projection_curve())),
        USDCurrency(),
        leg(leg1_nominal * spot_fx, GBPLibor(Period(3, TimeUnit.Months), gbp_projection_curve())),
        GBPCurrency(),
    )


def _engine(
    foreign: Currency, foreign_curve: YieldTermStructure, spot_fx: float
) -> DiscountingConstNotionalCrossCurrencySwapEngine:
    return DiscountingConstNotionalCrossCurrencySwapEngine(
        USDCurrency(), usd_discount_curve(), foreign, foreign_curve, SimpleQuote(1.0 / spot_fx)
    )


def _set_par_coupons(at_par: bool) -> None:
    if at_par:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()


def _check(
    swap: ConstNotionalCrossCurrencySwap,
    npv: float,
    legs: list[tuple[float, float, float]],
) -> None:
    """``legs`` has the value, the BPS and the rate of exchange of each leg."""
    failures: list[str] = []

    def compare(what: str, calculated: float | None, expected: float, tolerance: float) -> None:
        if calculated is None or not abs(calculated - expected) <= tolerance:
            failures.append(f"{what}: {calculated}, expected {expected}")

    compare("NPV", swap.npv(), npv, _TOLERANCE)
    for i, (leg_npv, leg_bps, fx) in enumerate(legs):
        compare(f"leg {i} NPV", swap.leg_npv(i), leg_npv, _TOLERANCE)
        compare(f"leg {i} BPS", swap.leg_bps(i), leg_bps, _TOLERANCE)
        compare(f"leg {i} NPV in its currency", swap.in_ccy_leg_npv(i), leg_npv * fx, _TOLERANCE * fx)
        compare(f"leg {i} BPS in its currency", swap.in_ccy_leg_bps(i), leg_bps * fx, _TOLERANCE * fx)
    assert failures == []


def test_fix_fix_xccy_swap_pricing() -> None:
    spot_fx = 1.22
    swap = _make_fix_fix_swap(125_000_000.0, spot_fx)
    swap.set_pricing_engine(_engine(CHFCurrency(), chf_discount_curve(), spot_fx))
    _check(
        swap,
        -21108172.67,
        [(-17892458.36, -58317.61, 1.0), (-3215714.30, 58542.62, spot_fx)],
    )


@pytest.mark.parametrize("at_par", [True, False])
def test_float_fix_xccy_swap_pricing(at_par: bool) -> None:
    _set_par_coupons(at_par)
    spot_fx = 6.4304
    swap = _make_fix_float_swap(10_000_000.0, spot_fx)
    swap.set_pricing_engine(_engine(TRYCurrency(), try_discount_curve(), spot_fx))
    _check(
        swap,
        218961.99 if at_par else 218981.99,
        [(77054.99, -2591.34, spot_fx), (141906.99 if at_par else 141926.99, 4730.19, 1.0)],
    )


@pytest.mark.parametrize("at_par", [True, False])
def test_float_float_xccy_swap_pricing(at_par: bool) -> None:
    _set_par_coupons(at_par)
    spot_fx = 1.35
    swap = _make_float_float_swap(125_000_000.0, spot_fx)
    swap.set_pricing_engine(_engine(GBPCurrency(), gbp_discount_curve(), spot_fx))
    leg_npv = 1773829.64 if at_par else 1773772.22
    _check(swap, 0.0, [(-leg_npv, -59127.58, 1.0), (leg_npv, 58317.61, spot_fx)])
