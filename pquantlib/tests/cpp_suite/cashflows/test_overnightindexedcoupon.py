"""Overnight-indexed coupons: rates, accrued amounts, lookback, lockout, observation shift, options and legs.

# C++ parity: test-suite/overnightindexedcoupon.cpp (v1.44.1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pytest

from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.capped_floored_coupon import CappedFlooredOvernightIndexedCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon, OvernightLeg
from pquantlib.cashflows.overnight_indexed_coupon_pricer import (
    ArithmeticAveragedOvernightIndexedCouponPricer,
    CompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.math.interpolations.cubic_interpolation import Cubic
from pquantlib.math.rounding import ClosestRounding
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.yield_.discount_curve import DiscountCurve
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate
from ._tools import APR, AUG, DEC, JAN, JUL, JUN, MAR, MAY, NOV, OCT, SEP, Checks, date, days, months
from ._tools import set_evaluation_date as set_today

_FIXINGS = {
    date(21, 6, 2019): 0.0237, date(24, 6, 2019): 0.0239, date(25, 6, 2019): 0.0241, date(26, 6, 2019): 0.0243,
    date(27, 6, 2019): 0.0242, date(28, 6, 2019): 0.025, date(1, 7, 2019): 0.0242, date(2, 7, 2019): 0.0251,
    date(3, 7, 2019): 0.0256, date(5, 7, 2019): 0.0259, date(8, 7, 2019): 0.0248, date(9, 7, 2019): 0.0245,
    date(10, 7, 2019): 0.0246, date(11, 7, 2019): 0.0241, date(12, 7, 2019): 0.0236, date(15, 7, 2019): 0.0246,
    date(16, 7, 2019): 0.0247, date(17, 7, 2019): 0.0247, date(18, 7, 2019): 0.0246, date(19, 7, 2019): 0.0241,
    date(22, 7, 2019): 0.024, date(23, 7, 2019): 0.024, date(24, 7, 2019): 0.0241, date(25, 7, 2019): 0.0242,
    date(26, 7, 2019): 0.0241, date(29, 7, 2019): 0.024, date(30, 7, 2019): 0.0239, date(31, 7, 2019): 0.0255,
    date(1, 8, 2019): 0.0219, date(2, 8, 2019): 0.0219, date(5, 8, 2019): 0.0213, date(18, 10, 2021): 0.0008,
    date(19, 10, 2021): 0.0009, date(20, 10, 2021): 0.0008, date(21, 10, 2021): 0.0010, date(22, 10, 2021): 0.0012,
    date(25, 10, 2021): 0.0011, date(26, 10, 2021): 0.0013, date(27, 10, 2021): 0.0012, date(28, 10, 2021): 0.0012,
    date(29, 10, 2021): 0.0008, date(1, 11, 2021): 0.0009, date(2, 11, 2021): 0.0010, date(3, 11, 2021): 0.0011,
    date(4, 11, 2021): 0.0014, date(5, 11, 2021): 0.0013, date(8, 11, 2021): 0.0011, date(9, 11, 2021): 0.0009,
    date(10, 11, 2021): 0.0008, date(12, 11, 2021): 0.0007, date(15, 11, 2021): 0.0008, date(16, 11, 2021): 0.0008,
    date(17, 11, 2021): 0.0007, date(18, 11, 2021): 0.0009, date(19, 11, 2021): 0.0010, date(22, 11, 2021): 0.0009,
}
_LEG_FIXINGS = {
    date(2, 6, 2025): 0.0435, date(3, 6, 2025): 0.0432, date(4, 6, 2025): 0.0428, date(5, 6, 2025): 0.0429,
    date(6, 6, 2025): 0.0429, date(9, 6, 2025): 0.0429, date(10, 6, 2025): 0.0428, date(11, 6, 2025): 0.0428,
    date(12, 6, 2025): 0.0428, date(13, 6, 2025): 0.0428, date(16, 6, 2025): 0.0432, date(17, 6, 2025): 0.0431,
    date(18, 6, 2025): 0.0428, date(20, 6, 2025): 0.0429, date(23, 6, 2025): 0.0429, date(24, 6, 2025): 0.0430,
    date(25, 6, 2025): 0.0436, date(26, 6, 2025): 0.0440, date(27, 6, 2025): 0.0439, date(30, 6, 2025): 0.0445,
    date(1, 7, 2025): 0.0444, date(2, 7, 2025): 0.0440, date(3, 7, 2025): 0.0435, date(7, 7, 2025): 0.0433,
    date(8, 7, 2025): 0.0434, date(9, 7, 2025): 0.0432, date(10, 7, 2025): 0.0431, date(11, 7, 2025): 0.0431,
    date(14, 7, 2025): 0.0433, date(15, 7, 2025): 0.0437, date(16, 7, 2025): 0.0434, date(17, 7, 2025): 0.0434,
    date(18, 7, 2025): 0.0430, date(21, 7, 2025): 0.0428, date(22, 7, 2025): 0.0428, date(23, 7, 2025): 0.0428,
    date(24, 7, 2025): 0.0430, date(25, 7, 2025): 0.0436, date(28, 7, 2025): 0.0436, date(29, 7, 2025): 0.0436,
    date(30, 7, 2025): 0.0432, date(31, 7, 2025): 0.0439, date(1, 8, 2025): 0.0434,
}


class _CommonVars:
    notional = 10000.0

    def __init__(self, evaluation_date: Date | None = None) -> None:
        self.today = date(23, NOV, 2021) if evaluation_date is None else evaluation_date
        set_today(self.today)
        self.forecast_curve = RelinkableYieldTermStructure()
        self.sofr = Sofr(self.forecast_curve)
        self.sofr.add_fixings(_FIXINGS.keys(), _FIXINGS.values())

    def coupon(
        self,
        start: Date,
        end: Date,
        fixing_days: int | None = None,
        lockout_days: int = 0,
        observation_shift: bool = False,
        telescopic: bool = False,
        averaging: RateAveraging = RateAveraging.Compound,
        payment_date: Date | None = None,
        notional: float = 10000.0,
        day_counter: DayCounter | None = None,
        rate_start: Date | None = None,
        rate_end: Date | None = None,
        ex_coupon_date: Date | None = None,
    ) -> OvernightIndexedCoupon:
        return OvernightIndexedCoupon(
            end if payment_date is None else payment_date, notional, start, end, self.sofr, 1.0, 0.0, None, None,
            day_counter, telescopic, averaging, fixing_days, lockout_days, observation_shift, False,
            rate_start, rate_end, ex_coupon_date,
        )

    def spreaded_coupon(
        self, start: Date, end: Date, spread: float, compound_spread_daily: bool = True
    ) -> OvernightIndexedCoupon:
        return OvernightIndexedCoupon(
            end, self.notional, start, end, self.sofr, 1.0, spread, compound_spread_daily=compound_spread_daily
        )


def _constant_vol(today: Date, volatility: float, dc: DayCounter) -> ConstantOptionletVolatility:
    return ConstantOptionletVolatility(
        reference_date=today,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        volatility=SimpleQuote(volatility),
        day_counter=dc,
    )


class _BlackPricerVars:
    notional = 1000000.0

    def __init__(self, volatility: float = 0.1) -> None:
        self.today = date(1, JUL, 2025)
        self.dc = Actual360()
        set_today(self.today)
        self.sofr = Sofr(flat_rate(0.04, self.dc, self.today))
        self.vol = _constant_vol(self.today, volatility, self.dc)

    def base_coupon(
        self, start: Date, end: Date, averaging: RateAveraging = RateAveraging.Compound
    ) -> OvernightIndexedCoupon:
        coupon = OvernightIndexedCoupon(
            end, self.notional, start, end, self.sofr, 1.0, 0.0, None, None, self.dc, False, averaging
        )
        coupon.set_pricer(
            CompoundingOvernightIndexedCouponPricer()
            if averaging == RateAveraging.Compound
            else ArithmeticAveragedOvernightIndexedCouponPricer()
        )
        return coupon

    def coupon(
        self,
        start: Date,
        end: Date,
        cap: float | None = None,
        floor: float | None = None,
        averaging: RateAveraging = RateAveraging.Compound,
    ) -> CappedFlooredOvernightIndexedCoupon:
        return CappedFlooredOvernightIndexedCoupon(self.base_coupon(start, end, averaging), cap, floor)


class _LegVars:
    notional = 1000000.0

    def __init__(self) -> None:
        self.today = date(1, JUN, 2025)
        self.dc = Actual360()
        set_today(self.today)
        self.forecast_curve = RelinkableYieldTermStructure()
        self.sofr = Sofr(self.forecast_curve)
        self.schedule = Schedule.from_rule(
            date(1, JUL, 2025), date(1, JUL, 2026), months(3), UnitedStates(UnitedStates.Market.GovernmentBond),
            BusinessDayConvention.ModifiedFollowing, BusinessDayConvention.ModifiedFollowing,
            DateGeneration.Forward, False,
        )
        self.sofr.add_fixings(_LEG_FIXINGS.keys(), _LEG_FIXINGS.values())

    def leg(
        self,
        lookback_days: int | None = None,
        lockout_days: int = 0,
        observation_shift: bool = False,
        telescopic: bool = False,
        averaging: RateAveraging = RateAveraging.Compound,
        gearings: list[float] | None = None,
        spreads: list[float] | None = None,
        caps: list[float] | None = None,
        floors: list[float] | None = None,
    ) -> list[CashFlow]:
        leg = (
            OvernightLeg(self.schedule, self.sofr)
            .with_notionals(self.notional)
            .with_payment_day_counter(self.dc)
            .with_averaging_method(averaging)
            .with_lockout_days(lockout_days)
            .with_observation_shift(observation_shift)
            .with_telescopic_value_dates(telescopic)
        )
        if lookback_days is not None:
            leg.with_lookback_days(lookback_days)
        if gearings:
            leg.with_gearings(gearings)
        if spreads:
            leg.with_spreads(spreads)
        if caps:
            leg.with_caps(caps)
        if floors:
            leg.with_floors(floors)
        if caps or floors:
            vol = _constant_vol(self.today, 0.05, self.dc)
            leg.with_coupon_pricer(
                BlackCompoundingOvernightIndexedCouponPricer(vol)
                if averaging == RateAveraging.Compound
                else BlackAveragingOvernightIndexedCouponPricer(vol)
            )
        return leg.build()

    def set_flat_forecast_curve(self) -> None:
        self.forecast_curve.link_to(flat_rate(0.0010, Actual360()))

    def set_forecast_curve(self) -> None:
        zero_rates = {
            self.today: 0.0434, date(30, JUL, 2025): 0.0436, date(29, AUG, 2025): 0.0431,
            date(30, SEP, 2025): 0.0413, date(30, DEC, 2025): 0.0390, date(30, MAR, 2026): 0.0370,
            date(30, JUN, 2026): 0.0348,
        }
        curve = InterpolatedZeroCurve(
            list(zero_rates), list(zero_rates.values()), self.dc, UnitedStates(UnitedStates.Market.SOFR),
            interpolator=Cubic().interpolate,
        )
        curve.enable_extrapolation()
        self.forecast_curve.link_to(curve)


def _overnight(flow: CashFlow) -> OvernightIndexedCoupon:
    assert isinstance(flow, OvernightIndexedCoupon)
    return flow


# --- rates and amounts ---------------------------------------------------------
#
# The expected values come from manual calculations on the past dates and rates.


def test_past_coupon_rate() -> None:
    common = _CommonVars()
    coupon = common.coupon(date(18, OCT, 2021), date(18, NOV, 2021))
    expected_rate = 0.000987136104
    checks = Checks()
    checks.close(coupon.rate(), expected_rate, 1e-12, "coupon rate")
    checks.close(coupon.amount(), common.notional * expected_rate * 31.0 / 360, 1e-8, "coupon amount")
    checks.done()


def test_past_spreaded_coupon_rate() -> None:
    common = _CommonVars()
    start, end = date(18, OCT, 2021), date(18, NOV, 2021)
    coupon = common.spreaded_coupon(start, end, 0.0001)
    coupon_with_simple_spread = common.spreaded_coupon(start, end, 0.0001, False)

    expected_rate = 0.0010871445057780704
    checks = Checks()
    checks.close(coupon.rate(), expected_rate, 1e-12, "coupon rate")
    checks.close(coupon.amount(), common.notional * expected_rate * 31.0 / 360, 1e-8, "coupon amount")
    checks.close(coupon_with_simple_spread.rate(), 0.0010871361040194164, 1e-12, "rate with the spread added once")
    checks.done()


def test_current_coupon_rate() -> None:
    common = _CommonVars()
    common.forecast_curve.link_to(flat_rate(0.0010, Actual360()))
    coupon = common.coupon(date(10, NOV, 2021), date(10, DEC, 2021))

    checks = Checks()

    def check(expected_rate: float, what: str) -> None:
        checks.close(coupon.rate(), expected_rate, 1e-12, "coupon rate,", what)
        expected_amount = common.notional * expected_rate * 30.0 / 360
        checks.close(coupon.amount(), expected_amount, 1e-8, "coupon amount,", what)

    check(0.000926701551, "today not fixed")
    common.sofr.add_fixing(date(23, NOV, 2021), 0.0007)
    check(0.000916700760, "today fixed")
    checks.done()


def test_future_coupon_rate() -> None:
    common = _CommonVars()
    common.forecast_curve.link_to(flat_rate(0.0010, Actual360()))
    coupon = common.coupon(date(10, DEC, 2021), date(10, JAN, 2022))
    expected_rate = 0.001000043057
    checks = Checks()
    checks.close(coupon.rate(), expected_rate, 1e-12, "coupon rate")
    checks.close(coupon.amount(), common.notional * expected_rate * 31.0 / 360, 1e-8, "coupon amount")
    checks.done()


def test_rate_when_today_is_holiday() -> None:
    common = _CommonVars()
    set_today(date(20, NOV, 2021))
    common.forecast_curve.link_to(flat_rate(0.0010, Actual360()))
    coupon = common.coupon(date(10, NOV, 2021), date(10, DEC, 2021))
    expected_rate = 0.000930035180
    checks = Checks()
    checks.close(coupon.rate(), expected_rate, 1e-12, "coupon rate")
    checks.close(coupon.amount(), common.notional * expected_rate * 30.0 / 360, 1e-8, "coupon amount")
    checks.done()


def test_accrued_amount_in_the_past() -> None:
    common = _CommonVars()
    coupon = common.coupon(date(18, OCT, 2021), date(18, JAN, 2022))
    expected = common.notional * 0.000987136104 * 31.0 / 360
    assert abs(coupon.accrued_amount(date(18, NOV, 2021)) - expected) <= 1e-8


def test_accrued_amount_spanning_today() -> None:
    common = _CommonVars()
    common.forecast_curve.link_to(flat_rate(0.0010, Actual360()))
    coupon = common.coupon(date(10, NOV, 2021), date(10, JAN, 2022))
    accrual_date = date(10, DEC, 2021)

    # today not fixed
    expected = common.notional * 0.000926701551 * 30.0 / 360
    assert abs(coupon.accrued_amount(accrual_date) - expected) <= 1e-8

    # today fixed
    common.sofr.add_fixing(date(23, NOV, 2021), 0.0007)
    expected = common.notional * 0.000916700760 * 30.0 / 360
    assert abs(coupon.accrued_amount(accrual_date) - expected) <= 1e-8


def test_accrued_amount_in_the_future() -> None:
    common = _CommonVars()
    common.forecast_curve.link_to(flat_rate(0.0010, Actual360()))
    coupon = common.coupon(date(10, DEC, 2021), date(10, MAR, 2022))
    expected = common.notional * 0.001000043057 * 31.0 / 360
    assert abs(coupon.accrued_amount(date(10, JAN, 2022)) - expected) <= 1e-8


def test_accrued_amount_on_past_holiday() -> None:
    common = _CommonVars()
    coupon = common.coupon(date(18, OCT, 2021), date(18, JAN, 2022))
    expected = common.notional * 0.000074724810
    assert abs(coupon.accrued_amount(date(13, NOV, 2021)) - expected) <= 1e-8


def test_accrued_amount_on_future_holiday() -> None:
    common = _CommonVars()
    common.forecast_curve.link_to(flat_rate(0.0010, Actual360()))
    coupon = common.coupon(date(10, DEC, 2021), date(10, MAR, 2022))
    expected = common.notional * 0.000100005012
    assert abs(coupon.accrued_amount(date(15, JAN, 2022)) - expected) <= 1e-8


# --- lookback, lockout and observation shift -----------------------------------
#
# The past coupons are examples of the New York Fed:
# https://www.newyorkfed.org/medialibrary/Microsites/arrc/files/2020/ARRC-BWLG-Examples-Other-Lookback-Options.xlsx


def test_past_coupon_rate_with_lookback() -> None:
    coupon = _CommonVars().coupon(date(1, JUL, 2019), date(15, JUL, 2019), 5)
    assert abs(coupon.rate() - 0.024781644454) <= 1e-12


def test_past_coupon_rate_with_lookback_and_observation_shift() -> None:
    coupon = _CommonVars().coupon(date(1, JUL, 2019), date(31, JUL, 2019), 5, 0, True)
    assert abs(coupon.rate() - 0.024603611707) <= 1e-12


def test_past_coupon_rate_with_lockout() -> None:
    coupon = _CommonVars().coupon(date(1, JUL, 2019), date(31, JUL, 2019), None, 3)
    # the lockout date, and the days T-2, T-1 and T
    assert coupon.fixing_dates()[-4:] == [date(25, JUL, 2019)] * 4


def test_past_coupon_rate_with_lookback_observation_shift_and_lockout() -> None:
    coupon = _CommonVars().coupon(date(1, JUL, 2019), date(31, JUL, 2019), 5, 3, True)
    assert abs(coupon.rate() - 0.024693783702) <= 1e-12


def test_incorrect_number_of_lockout_days() -> None:
    common = _CommonVars()
    start, end = date(1, JUL, 2019), date(31, JUL, 2019)
    fixings = len(common.coupon(start, end).fixing_dates())
    with pytest.raises(LibraryException):
        common.coupon(start, end, None, fixings)
    with pytest.raises(LibraryException):
        common.coupon(start, end, None, -1)


def _future_coupons() -> _CommonVars:
    common = _CommonVars(date(12, MAR, 2019))
    common.forecast_curve.link_to(flat_rate(0.0250, Actual360()))
    return common


def test_future_coupon_rate_with_lookback() -> None:
    common = _future_coupons()
    start = date(1, JUL, 2019)
    checks = Checks()
    for end, expected in ((date(8, JUL, 2019), 0.0250050849311315), (date(15, JUL, 2019), 0.0250118464503275)):
        checks.close(common.coupon(start, end, 5, 0, False).rate(), expected, 1e-12, "coupon rate until", end)
    checks.done()


def test_future_coupon_rate_with_lookback_and_observation_shift() -> None:
    coupon = _future_coupons().coupon(date(1, JUL, 2019), date(8, JUL, 2019), 5, 0, True)
    assert abs(coupon.rate() - 0.025003472543756455) <= 1e-12


def _rate_with_two_days_of_lockout(common: _CommonVars, days_of_last_fixing: float, days: float) -> float:
    curve = common.forecast_curve
    lockout_fixing = common.sofr.fixing(date(10, JUL, 2019))
    return (
        (
            curve.discount(date(1, JUL, 2019)) / curve.discount(date(11, JUL, 2019))
            * (1.0 + 1.0 / 360.0 * lockout_fixing)
            * (1.0 + days_of_last_fixing / 360.0 * lockout_fixing)
            - 1.0
        )
        * 360.0
        / days
    )


def test_future_coupon_rate_with_lookout() -> None:
    common = _future_coupons()
    coupon = common.coupon(date(1, JUL, 2019), date(15, JUL, 2019), None, 2, False)
    expected = _rate_with_two_days_of_lockout(common, 3.0, 14)
    assert abs(coupon.rate() - expected) <= 1e-12


def test_partially_accrued_amount_of_future_coupon_with_lookout() -> None:
    common = _future_coupons()
    coupon = common.coupon(date(1, JUL, 2019), date(15, JUL, 2019), None, 2, False)
    accrual_date = date(14, JUL, 2019)
    rate = _rate_with_two_days_of_lockout(common, 2.0, 13)
    expected = coupon.nominal() * coupon.accrued_period(accrual_date) * rate
    assert abs(coupon.accrued_amount(accrual_date) - expected) <= 1e-12


def test_telescopic_formula_when_lookback_with_observation_shift_and_no_index_fixing_delay() -> None:
    common = _future_coupons()
    start, end = date(1, JUL, 2019), date(15, JUL, 2019)
    coupon = common.coupon(start, end, 3, 0, True)
    rate = coupon.rate()

    checks = Checks()
    telescopic = common.coupon(start, end, 3, 0, True, True)
    checks.close(telescopic.rate(), rate, 1e-12, "rate with telescopic value dates")

    curve = common.forecast_curve
    by_discounts = (curve.discount(date(26, JUN, 2019)) / curve.discount(date(10, JUL, 2019)) - 1.0) * 360.0 / 14
    checks.close(rate, by_discounts, 1e-12, "rate by the telescopic formula")

    by_fixings = 1.0
    for fixing_date, dt in zip(coupon.fixing_dates(), coupon.dt(), strict=True):
        by_fixings *= 1.0 + dt * coupon.index().fixing(fixing_date)
    by_fixings = (by_fixings - 1.0) / coupon.accrual_period()
    checks.close(rate, by_fixings, 1e-12, "rate by the iterative formula")
    checks.done()


def test_error_when_telescopic_value_dates_enforced_with_lookback() -> None:
    common = _CommonVars()
    with pytest.raises(LibraryException):
        common.coupon(date(1, JUL, 2019), date(31, JUL, 2019), 2, 0, False, True)


def test_error_when_lookback_or_lockout_applied_for_simple_averaging() -> None:
    common = _CommonVars()
    start, end = date(1, JUL, 2019), date(31, JUL, 2019)
    with pytest.raises(LibraryException):
        common.coupon(start, end, 2, 0, False, False, RateAveraging.Simple)
    with pytest.raises(LibraryException):
        common.coupon(start, end, None, 2, False, False, RateAveraging.Simple)
    with pytest.raises(LibraryException):
        common.coupon(start, end, None, 0, True, False, RateAveraging.Simple)


# --- caps and floors -----------------------------------------------------------


def _check_caplet_and_floorlet(
    averaging: RateAveraging, capped: float, floored: float, capped_and_floored: float
) -> None:
    market = _BlackPricerVars()
    start, end = date(1, JUL, 2035), date(1, OCT, 2035)
    cap, floor = 0.045, 0.035
    pricer = (
        BlackCompoundingOvernightIndexedCouponPricer(market.vol)
        if averaging == RateAveraging.Compound
        else BlackAveragingOvernightIndexedCouponPricer(market.vol)
    )
    checks = Checks()

    vanilla = market.base_coupon(start, end, averaging)
    expected = vanilla.rate()
    vanilla.set_pricer(pricer)
    checks.close(vanilla.rate(), expected, 1e-8, "base rate")

    for c, f, expected in ((cap, None, capped), (None, floor, floored), (cap, floor, capped_and_floored)):
        coupon = market.coupon(start, end, c, f, averaging)
        coupon.set_pricer(pricer)
        if averaging == RateAveraging.Compound and c is None:
            checks.that(not coupon.is_calculated(), "the floored coupon is calculated before it was asked")
        rate = coupon.rate()
        checks.that(c is None or rate <= c + 1e-8, "rate", rate, "above the cap")
        checks.that(f is None or rate >= f - 1e-8, "rate", rate, "below the floor")
        checks.close(rate, expected, 1e-8, "rate with cap", c, "and floor", f)
    checks.done()


def test_black_overnight_indexed_coupon_pricer_caplet_floorlet() -> None:
    _check_caplet_and_floorlet(RateAveraging.Compound, 0.036862168, 0.04281620, 0.039473179)


def test_black_average_on_indexed_coupon_pricer_caplet_floorlet() -> None:
    _check_caplet_and_floorlet(RateAveraging.Simple, 0.036745802, 0.042671405, 0.039412858)


def test_black_on_pricer_consistency_with_no_vol() -> None:
    market = _BlackPricerVars(volatility=0.0)
    start, end = date(1, JUL, 2035), date(1, OCT, 2035)
    coupon = market.coupon(start, end, 0.045, 0.035)
    pricer = BlackCompoundingOvernightIndexedCouponPricer(market.vol)
    coupon.set_pricer(pricer)

    base = market.base_coupon(start, end)
    base.set_pricer(CompoundingOvernightIndexedCouponPricer())
    assert abs(coupon.rate() - base.rate()) <= 1e-10
    base.set_pricer(pricer)
    assert abs(coupon.rate() - base.rate()) <= 1e-10


def test_black_on_averaging_pricer_consistency_with_no_vol() -> None:
    market = _BlackPricerVars(volatility=0.0)
    start, end = date(1, JUL, 2035), date(1, OCT, 2035)
    coupon = market.coupon(start, end, 0.045, 0.035, RateAveraging.Simple)
    pricer = BlackAveragingOvernightIndexedCouponPricer(market.vol)
    coupon.set_pricer(pricer)

    base = market.base_coupon(start, end, RateAveraging.Simple)
    base.set_pricer(ArithmeticAveragedOvernightIndexedCouponPricer())
    assert abs(coupon.rate() - base.rate()) <= 1e-10
    base.set_pricer(pricer)
    assert abs(coupon.rate() - base.rate()) <= 1e-10


# --- legs ----------------------------------------------------------------------


def test_overnight_leg_basic_functionality() -> None:
    common = _LegVars()
    common.set_flat_forecast_curve()
    leg = common.leg()
    assert len(leg) == 4
    for flow in leg:
        coupon = _overnight(flow)
        assert coupon.nominal() == common.notional
        assert coupon.averaging_method() == RateAveraging.Compound
        assert coupon.lockout_days() == 0
        assert not coupon.apply_observation_shift()


def test_overnight_leg_with_lookback() -> None:
    common = _LegVars()
    common.set_flat_forecast_curve()
    for flow in common.leg(5):
        coupon = _overnight(flow)
        assert coupon.fixing_days() in (5, common.sofr.fixing_days())


def test_overnight_leg_with_lockout() -> None:
    common = _LegVars()
    common.set_flat_forecast_curve()
    for flow in common.leg(None, 3):
        assert _overnight(flow).lockout_days() == 3


def test_overnight_leg_with_observation_shift() -> None:
    common = _LegVars()
    common.set_flat_forecast_curve()
    for flow in common.leg(None, 0, True):
        assert _overnight(flow).apply_observation_shift()


def test_overnight_leg_with_gearings_and_spreads() -> None:
    common = _LegVars()
    common.set_forecast_curve()
    gearings = [1.0, 1.25, 2.0, 0.5]
    spreads = [0.0001, 0.0001, 0.0002, 0.0002]
    leg = common.leg(None, 0, False, False, RateAveraging.Compound, gearings, spreads)
    assert len(leg) == 4
    checks = Checks()
    for i, flow in enumerate(leg):
        coupon = _overnight(flow)
        checks.close_percent(coupon.gearing(), gearings[i], 1e-12, "gearing", i)
        checks.close_percent(coupon.spread(), spreads[i], 1e-12, "spread", i)
    checks.done()


def test_overnight_leg_npv() -> None:
    common = _LegVars()
    common.set_forecast_curve()
    discount_curve = flat_rate(0.0015, Actual360())
    npv = 0.0
    for flow in common.leg(None, 3, False, True, RateAveraging.Compound):
        npv += flow.amount() * discount_curve.discount(flow.date())
    assert abs(npv - 34883.949669756257) <= 1e-8


def test_overnight_leg_with_caps_and_floors() -> None:
    common = _LegVars()
    common.set_forecast_curve()
    discount_curve = flat_rate(0.0015, Actual360())
    caps = [0.0435, 0.0435, 0.04, 0.04]
    floors = [0.025, 0.025, 0.025, 0.025]
    leg = common.leg(None, 0, False, False, RateAveraging.Compound, None, None, caps, floors)
    assert len(leg) == 4

    checks = Checks()
    npv = 0.0
    for i, coupon in enumerate(leg):
        assert isinstance(coupon, CappedFlooredOvernightIndexedCoupon)
        cap, floor = coupon.cap(), coupon.floor()
        assert cap is not None
        assert floor is not None
        checks.close_percent(cap, caps[i], 1e-12, "cap", i)
        checks.close_percent(floor, floors[i], 1e-12, "floor", i)
        checks.that(coupon.is_capped(), "coupon", i, "is not capped")
        checks.that(coupon.is_floored(), "coupon", i, "is not floored")
        npv += coupon.amount() * discount_curve.discount(coupon.date())
    checks.close(npv, 34648.328606210489, 1e-8, "NPV")
    checks.done()


def test_overnight_leg_simple_averaging() -> None:
    common = _LegVars()
    common.set_flat_forecast_curve()
    for flow in common.leg(None, 0, False, False, RateAveraging.Simple):
        assert _overnight(flow).averaging_method() == RateAveraging.Simple


def test_overnight_leg_error_conditions() -> None:
    """Simple averaging takes no lookback, no lockout and no observation shift."""
    common = _LegVars()
    common.set_flat_forecast_curve()
    with pytest.raises(LibraryException):
        common.leg(5, 0, False, False, RateAveraging.Simple)
    with pytest.raises(LibraryException):
        common.leg(None, 3, False, False, RateAveraging.Simple)
    with pytest.raises(LibraryException):
        common.leg(None, 0, True, False, RateAveraging.Simple)


def test_overnight_coupon_amount_rounding() -> None:
    common = _CommonVars()
    common.forecast_curve.link_to(flat_rate(0.0010, Actual360()))
    start, end = date(10, DEC, 2021), date(10, JAN, 2022)
    unrounded = common.coupon(start, end)
    rounded = OvernightIndexedCoupon(end, common.notional, start, end, common.sofr, rounding_precision=5)

    assert rounded.amount() != unrounded.amount()
    expected = common.notional * ClosestRounding(5)(unrounded.rate()) * unrounded.accrual_period()
    checks = Checks()
    checks.close_percent(rounded.amount(), expected, 1e-10, "amount with the rounded rate")
    checks.done()


def test_overnight_indexed_coupon_payment_before_accrual_end() -> None:
    accrual_start = date(18, SEP, 2025)
    set_today(accrual_start)
    estr = Estr(FlatForward(accrual_start, SimpleQuote(0.05), Actual365Fixed()))
    calendar = WeekendsOnly()
    accrual_end = calendar.advance_period(accrual_start, months(6))
    payment_date = calendar.advance_period(accrual_end, days(-1))
    with pytest.raises(LibraryException):
        OvernightIndexedCoupon(payment_date, 1.0, accrual_start, accrual_end, estr)


# --- accrual dates on holidays of the index ------------------------------------
#
# Good Friday is the only holiday of SOFR's fixing calendar that is not in the calendar of the Federal Reserve,
# which makes the coupons of SOFR swaps. These cases have fixings of their own around it.


def test_interest_calculated_accrual_date_fixing_holiday() -> None:
    """Two coupons that meet at a holiday compound to the coupon over both periods."""
    common = _CommonVars(date(19, APR, 2023))
    sofr = common.sofr
    calendar = sofr.fixing_calendar()
    common.forecast_curve.link_to(flat_rate(0.0432, Actual360()))
    past_dates = (
        MakeSchedule()
        .from_date(date(15, OCT, 2021))
        .to(date(14, APR, 2023))
        .with_tenor(days(1))
        .with_calendar(calendar)
        .with_convention(sofr.business_day_convention())
        .forwards()
        .build()
        .dates
    )
    sofr.clear_fixings()
    sofr.add_fixings(past_dates, [0.048] * len(past_dates))
    dc = sofr.day_counter()

    def coupon(start: Date, end: Date, payment_date: Date) -> OvernightIndexedCoupon:
        return OvernightIndexedCoupon(payment_date, 10000000.0, start, end, sofr)

    def factor(c: OvernightIndexedCoupon) -> float:
        return 1.0 + c.rate() * c.accrual_period()

    checks = Checks()
    for name, start, end, split_at in (
        ("fixed", date(15, OCT, 2021), date(17, APR, 2023), date(15, APR, 2022)),
        ("forward", date(18, OCT, 2024), date(20, APR, 2026), date(18, APR, 2025)),
    ):
        assert calendar.is_holiday(split_at)
        total = coupon(start, end, calendar.advance(end, 2, TimeUnit.Days))
        left = coupon(start, split_at, calendar.advance(split_at, 2, TimeUnit.Days))
        right = coupon(split_at, end, total.date())

        value_date = calendar.adjust(split_at, BusinessDayConvention.Preceding)
        maturity_date = calendar.adjust(split_at, BusinessDayConvention.Following)
        fixing = sofr.fixing(value_date)
        adjustment = (
            (1.0 + fixing * dc.year_fraction(value_date, maturity_date))
            / (1.0 + fixing * dc.year_fraction(value_date, split_at))
            / (1.0 + fixing * dc.year_fraction(split_at, maturity_date))
        )
        checks.close(factor(left) * factor(right) * adjustment, factor(total), 1e-12, "compound factor,", name)
    checks.done()


@dataclass(frozen=True)
class _AccrualCase:
    name: str
    start: Date
    end: Date
    lookback_days: int
    observation_shift: bool
    lockout_days: int
    day_counter: DayCounter | None
    telescopic_lower_cut: Date | None
    telescopic_upper_cut: Date | None
    accruals: dict[Date, float]


_SOFR_FIXINGS = {
    date(10, 10, 2024): 0.0482, date(11, 10, 2024): 0.0481, date(15, 10, 2024): 0.0486, date(16, 10, 2024): 0.0486,
    date(17, 10, 2024): 0.0485, date(18, 10, 2024): 0.0484, date(21, 10, 2024): 0.0482, date(22, 10, 2024): 0.0483,
    date(23, 10, 2024): 0.0483, date(24, 10, 2024): 0.0483, date(25, 10, 2024): 0.0483, date(28, 10, 2024): 0.0482,
    date(29, 10, 2024): 0.0482, date(30, 10, 2024): 0.0481, date(31, 10, 2024): 0.049, date(1, 11, 2024): 0.0486,
    date(4, 11, 2024): 0.0482, date(5, 11, 2024): 0.0482, date(6, 11, 2024): 0.0481, date(7, 11, 2024): 0.0482,
    date(8, 11, 2024): 0.046, date(12, 11, 2024): 0.046, date(13, 11, 2024): 0.0459, date(14, 11, 2024): 0.0458,
    date(15, 11, 2024): 0.0457, date(18, 11, 2024): 0.0457, date(19, 11, 2024): 0.0457, date(20, 11, 2024): 0.0456,
    date(21, 11, 2024): 0.0457, date(22, 11, 2024): 0.0457, date(25, 11, 2024): 0.0458, date(26, 11, 2024): 0.0458,
    date(27, 11, 2024): 0.0457, date(29, 11, 2024): 0.0459, date(2, 12, 2024): 0.0464, date(3, 12, 2024): 0.0464,
    date(4, 12, 2024): 0.0459, date(5, 12, 2024): 0.0459, date(6, 12, 2024): 0.046, date(9, 12, 2024): 0.0463,
    date(10, 12, 2024): 0.0464, date(11, 12, 2024): 0.0462, date(12, 12, 2024): 0.0462, date(13, 12, 2024): 0.046,
    date(16, 12, 2024): 0.0465, date(17, 12, 2024): 0.0462, date(18, 12, 2024): 0.0457, date(19, 12, 2024): 0.043,
    date(20, 12, 2024): 0.043, date(23, 12, 2024): 0.0431, date(24, 12, 2024): 0.044, date(26, 12, 2024): 0.0453,
    date(27, 12, 2024): 0.0446, date(30, 12, 2024): 0.0437, date(31, 12, 2024): 0.0449, date(2, 1, 2025): 0.044,
    date(3, 1, 2025): 0.0431, date(6, 1, 2025): 0.0427, date(7, 1, 2025): 0.0427, date(8, 1, 2025): 0.0429,
    date(9, 1, 2025): 0.043, date(10, 1, 2025): 0.043, date(13, 1, 2025): 0.0429, date(14, 1, 2025): 0.0428,
    date(15, 1, 2025): 0.0428, date(16, 1, 2025): 0.0429, date(17, 1, 2025): 0.0429, date(21, 1, 2025): 0.0429,
    date(22, 1, 2025): 0.043, date(23, 1, 2025): 0.0435, date(24, 1, 2025): 0.0434, date(27, 1, 2025): 0.0434,
    date(28, 1, 2025): 0.0435, date(29, 1, 2025): 0.0435, date(30, 1, 2025): 0.0436, date(31, 1, 2025): 0.0438,
    date(3, 2, 2025): 0.0435, date(4, 2, 2025): 0.0433, date(5, 2, 2025): 0.0433, date(6, 2, 2025): 0.0436,
    date(7, 2, 2025): 0.0435, date(10, 2, 2025): 0.0435, date(11, 2, 2025): 0.0434, date(12, 2, 2025): 0.0432,
    date(13, 2, 2025): 0.0433, date(14, 2, 2025): 0.0433, date(18, 2, 2025): 0.0437, date(19, 2, 2025): 0.0435,
    date(20, 2, 2025): 0.0433, date(21, 2, 2025): 0.0434, date(24, 2, 2025): 0.0434, date(25, 2, 2025): 0.0433,
    date(26, 2, 2025): 0.0433, date(27, 2, 2025): 0.0436, date(28, 2, 2025): 0.0439, date(3, 3, 2025): 0.0433,
    date(4, 3, 2025): 0.0433, date(5, 3, 2025): 0.0434, date(6, 3, 2025): 0.0435, date(7, 3, 2025): 0.0434,
    date(10, 3, 2025): 0.0433, date(11, 3, 2025): 0.0432, date(12, 3, 2025): 0.0431, date(13, 3, 2025): 0.043,
    date(14, 3, 2025): 0.043, date(17, 3, 2025): 0.0432, date(18, 3, 2025): 0.0431, date(19, 3, 2025): 0.0429,
    date(20, 3, 2025): 0.0429, date(21, 3, 2025): 0.043, date(24, 3, 2025): 0.0431, date(25, 3, 2025): 0.0433,
    date(26, 3, 2025): 0.0435, date(27, 3, 2025): 0.0436, date(28, 3, 2025): 0.0434, date(31, 3, 2025): 0.0441,
    date(1, 4, 2025): 0.0439, date(2, 4, 2025): 0.0437, date(3, 4, 2025): 0.0439, date(4, 4, 2025): 0.0435,
    date(7, 4, 2025): 0.0433, date(8, 4, 2025): 0.044, date(9, 4, 2025): 0.0442, date(10, 4, 2025): 0.0437,
    date(11, 4, 2025): 0.0433, date(14, 4, 2025): 0.0433, date(15, 4, 2025): 0.0436, date(16, 4, 2025): 0.0431,
    date(17, 4, 2025): 0.0432, date(21, 4, 2025): 0.0432, date(22, 4, 2025): 0.043, date(23, 4, 2025): 0.0428,
    date(24, 4, 2025): 0.0429, date(25, 4, 2025): 0.0433, date(28, 4, 2025): 0.0436, date(29, 4, 2025): 0.0436,
    date(30, 4, 2025): 0.0441, date(1, 5, 2025): 0.0439, date(2, 5, 2025): 0.0436, date(5, 5, 2025): 0.0433,
    date(6, 5, 2025): 0.0432, date(7, 5, 2025): 0.043, date(8, 5, 2025): 0.0429, date(9, 5, 2025): 0.0428,
    date(12, 5, 2025): 0.0428, date(13, 5, 2025): 0.043, date(14, 5, 2025): 0.0429, date(15, 5, 2025): 0.0431,
    date(16, 5, 2025): 0.043, date(19, 5, 2025): 0.0429, date(20, 5, 2025): 0.0427, date(21, 5, 2025): 0.0426,
    date(22, 5, 2025): 0.0426, date(23, 5, 2025): 0.0426, date(27, 5, 2025): 0.0431, date(28, 5, 2025): 0.0433,
    date(29, 5, 2025): 0.0433,
}
_ACCRUAL_CASES = [
    _AccrualCase(
        "coupon ends on a fixing holiday, vanilla case",
        date(18, 10, 2024), date(18, 4, 2025), 0, False, 0, None, None, None,
        {
            date(18, 10, 2024): 0.0, date(19, 10, 2024): 1344.444444444, date(20, 10, 2024): 2688.88888888,
            date(21, 10, 2024): 4033.333333333, date(22, 10, 2024): 5372.76224074,
            date(2, 3, 2025): 169984.93805796764, date(3, 3, 2025): 171224.80883054345,
            date(17, 4, 2025): 226499.35892772756, date(18, 4, 2025): 227726.5388507987,
            date(19, 4, 2025): 227726.5388507987, date(20, 4, 2025): 227726.5388507987,
            date(21, 4, 2025): 227726.5388507987, date(22, 4, 2025): 227726.5388507987, date(23, 4, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "coupon ends on a fixing holiday with obs-shift, but no lookback",
        date(18, 10, 2024), date(18, 4, 2025), 0, True, 0, None, None, None,
        {
            date(18, 10, 2024): 0.0, date(19, 10, 2024): 1344.444444444, date(20, 10, 2024): 2688.88888888,
            date(21, 10, 2024): 4033.333333333, date(22, 10, 2024): 5372.76224074,
            date(2, 3, 2025): 169984.93805796764, date(3, 3, 2025): 171224.80883054345,
            date(17, 4, 2025): 226499.35892772756, date(18, 4, 2025): 227726.5388507987,
            date(19, 4, 2025): 227726.5388507987, date(20, 4, 2025): 227726.5388507987,
            date(21, 4, 2025): 227726.5388507987, date(22, 4, 2025): 227726.5388507987, date(23, 4, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "coupon ends on a fixing holiday with 4d lockout",
        date(18, 10, 2024), date(18, 4, 2025), 0, False, 4, None, None, None,
        {
            date(18, 10, 2024): 0.0, date(19, 10, 2024): 1344.444444444, date(20, 10, 2024): 2688.88888888,
            date(21, 10, 2024): 4033.333333333, date(22, 10, 2024): 5372.76224074,
            date(2, 3, 2025): 169984.93805796764, date(3, 3, 2025): 171224.80883054345,
            date(17, 4, 2025): 226496.51858061668, date(18, 4, 2025): 227726.53885632323,
            date(19, 4, 2025): 227726.53885632323, date(20, 4, 2025): 227726.53885632323,
            date(21, 4, 2025): 227726.53885632323, date(22, 4, 2025): 227726.53885632323, date(23, 4, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "coupon ends on a fixing holiday with 4d lockout, with obs-shift but no lookback",
        date(18, 10, 2024), date(18, 4, 2025), 0, True, 4, None, None, None,
        {
            date(18, 10, 2024): 0.0, date(19, 10, 2024): 1344.444444444, date(20, 10, 2024): 2688.88888888,
            date(21, 10, 2024): 4033.333333333, date(22, 10, 2024): 5372.76224074,
            date(2, 3, 2025): 169984.93805796764, date(3, 3, 2025): 171224.80883054345,
            date(17, 4, 2025): 226496.51858061668, date(18, 4, 2025): 227726.53885632323,
            date(19, 4, 2025): 227726.53885632323, date(20, 4, 2025): 227726.53885632323,
            date(21, 4, 2025): 227726.53885632323, date(22, 4, 2025): 227726.53885632323, date(23, 4, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "coupon ends on a fixing holiday with 5d lookback",
        date(18, 10, 2024), date(18, 4, 2025), 5, False, 0, None, None, None,
        {
            date(18, 10, 2024): 0.0, date(19, 10, 2024): 1338.888888888, date(20, 10, 2024): 2677.777777777,
            date(21, 10, 2024): 4016.666666666, date(22, 10, 2024): 5353.314449075,
            date(2, 3, 2025): 171188.0732570225, date(3, 3, 2025): 172413.9709083072,
            date(17, 4, 2025): 227743.262731344, date(18, 4, 2025): 228984.79712184728,
            date(19, 4, 2025): 228984.79712184728, date(20, 4, 2025): 228984.79712184728,
            date(21, 4, 2025): 228984.79712184728, date(22, 4, 2025): 228984.79712184728, date(23, 4, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "coupon ends on a fixing holiday with 5d lookback and obs-shift",
        date(18, 10, 2024), date(18, 4, 2025), 5, True, 0, None, None, None,
        {
            date(18, 10, 2024): 0.0, date(19, 10, 2024): 1338.888888888, date(20, 10, 2024): 2677.777777777,
            date(21, 10, 2024): 4016.666666666, date(22, 10, 2024): 5347.239116048,
            date(1, 3, 2025): 169713.19769125758, date(2, 3, 2025): 170979.7140919386,
            date(3, 3, 2025): 172246.23049261962, date(17, 4, 2025): 227590.6084479198,
            date(18, 4, 2025): 228832.36294407956, date(19, 4, 2025): 228832.36294407956,
            date(20, 4, 2025): 228832.36294407956, date(21, 4, 2025): 228832.36294407956,
            date(22, 4, 2025): 228832.36294407956, date(23, 4, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "coupon ends on a fixing holiday with 5d lookback and 4d lockout",
        date(18, 10, 2024), date(18, 4, 2025), 5, False, 4, None, None, None,
        {
            date(18, 10, 2024): 0.0, date(19, 10, 2024): 1338.8888888887784,
            date(20, 10, 2024): 2677.7777777775568, date(21, 10, 2024): 4016.666666666,
            date(22, 10, 2024): 5353.314449074, date(2, 3, 2025): 171188.07325702257,
            date(3, 3, 2025): 172413.970908307, date(17, 4, 2025): 227714.85583612081,
            date(18, 4, 2025): 228950.70471453448, date(19, 4, 2025): 228950.70471453448,
            date(20, 4, 2025): 228950.70471453448, date(21, 4, 2025): 228950.70471453448,
            date(22, 4, 2025): 228950.70471453448, date(23, 4, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "coupon ends on a fixing holiday with 5d lookback, obs-shift, and 4d lockout",
        date(18, 10, 2024), date(18, 4, 2025), 5, True, 4, None, None, None,
        {
            date(18, 10, 2024): 0.0, date(19, 10, 2024): 1338.8888888887784,
            date(20, 10, 2024): 2677.7777777775568, date(21, 10, 2024): 4016.666666666,
            date(22, 10, 2024): 5347.2391160482857, date(1, 3, 2025): 169713.19769125758,
            date(2, 3, 2025): 170979.7140919386, date(3, 3, 2025): 172246.23049261962,
            date(17, 4, 2025): 227562.35458301706, date(18, 4, 2025): 228798.4531716943,
            date(19, 4, 2025): 228798.4531716943, date(20, 4, 2025): 228798.4531716943,
            date(21, 4, 2025): 228798.4531716943, date(22, 4, 2025): 228798.4531716943, date(23, 4, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "coupon starts on a fixing holiday",
        date(18, 4, 2025), date(19, 5, 2025), 0, False, 0, None, None, None,
        {
            date(18, 4, 2025): 0.0, date(19, 4, 2025): 1200.0, date(20, 4, 2025): 2400.0, date(21, 4, 2025): 3600.0,
            date(22, 4, 2025): 4800.432, date(15, 5, 2025): 32462.79161128074,
            date(16, 5, 2025): 33663.900351055265, date(17, 5, 2025): 34862.365761374473,
            date(18, 5, 2025): 36060.831171695892, date(19, 5, 2025): 37259.296582012881,
            date(20, 5, 2025): 37259.296582012881, date(21, 5, 2025): 37259.296582012881, date(22, 5, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "test daycounter different than index with lookback",
        date(18, 4, 2025), date(19, 5, 2025), 5, True, 0, Actual365Fixed(), None, None,
        {
            date(18, 4, 2025): 0.0, date(19, 4, 2025): 1197.2602739727813, date(20, 4, 2025): 2394.5205479455626,
            date(21, 4, 2025): 3591.780821918343, date(22, 4, 2025): 4756.5963949772768,
            date(15, 5, 2025): 32114.584259337709, date(16, 5, 2025): 33294.244344813727,
            date(17, 5, 2025): 34449.672542982727, date(18, 5, 2025): 35637.592285844192,
            date(19, 5, 2025): 36825.512028705671, date(20, 5, 2025): 36825.512028705671,
            date(21, 5, 2025): 36825.512028705671, date(22, 5, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "test daycounter different than index",
        date(18, 4, 2025), date(19, 5, 2025), 0, False, 0, Actual365Fixed(), None, None,
        {
            date(18, 4, 2025): 0.0, date(19, 4, 2025): 1183.5616438346101, date(20, 4, 2025): 2367.1232876714103,
            date(21, 4, 2025): 3550.6849315060199, date(22, 4, 2025): 4734.6726575326247,
            date(15, 5, 2025): 32018.095835783744, date(16, 5, 2025): 33202.751031177795,
            date(17, 5, 2025): 34384.799107109066, date(18, 5, 2025): 35566.847183042526,
            date(19, 5, 2025): 36748.895258971606, date(20, 5, 2025): 36748.895258971606,
            date(21, 5, 2025): 36748.895258971606, date(22, 5, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "lookback lands on a fixing holiday without obs-shift",
        date(25, 4, 2025), date(27, 5, 2025), 5, False, 0, None, None, None,
        {
            date(25, 4, 2025): 0.0, date(26, 4, 2025): 1200.0, date(27, 4, 2025): 2400.0, date(28, 4, 2025): 3600.0,
            date(22, 5, 2025): 32462.79161128074, date(23, 5, 2025): 33663.900351055265,
            date(24, 5, 2025): 34862.365761374473, date(25, 5, 2025): 36060.831171695892,
            date(26, 5, 2025): 37259.296582012881, date(27, 5, 2025): 38457.761992334308,
            date(28, 5, 2025): 38457.761992334308, date(29, 5, 2025): 38457.761992334308, date(30, 5, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "lookback lands on a fixing holiday with obs-shift",
        date(25, 4, 2025), date(27, 5, 2025), 5, True, 0, None, None, None,
        {
            date(25, 4, 2025): 0.0, date(26, 4, 2025): 1200.0, date(27, 4, 2025): 2400.0, date(28, 4, 2025): 3600.0,
            date(22, 5, 2025): 32463.887689144285, date(23, 5, 2025): 33665.178902847132,
            date(24, 5, 2025): 34857.396658668215, date(25, 5, 2025): 36059.3758537947,
            date(26, 5, 2025): 37261.355048921192, date(27, 5, 2025): 38463.334244047684,
            date(28, 5, 2025): 38463.334244047684, date(29, 5, 2025): 38463.334244047684, date(30, 5, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "Coupon period spans fixing holiday",
        date(14, 4, 2025), date(14, 5, 2025), 0, False, 0, None, None, None,
        {
            date(14, 4, 2025): 0.0, date(15, 4, 2025): 1202.7777777778858, date(16, 4, 2025): 2414.0345586420867,
            date(17, 4, 2025): 3611.5457944463355, date(18, 4, 2025): 4811.9791799416953,
            date(19, 4, 2025): 6012.4125654370528, date(10, 5, 2025): 31317.54145558663,
            date(11, 5, 2025): 32510.011880697577, date(12, 5, 2025): 33702.482305808524,
            date(13, 5, 2025): 34895.378045369798, date(14, 5, 2025): 36093.990548857757,
            date(15, 5, 2025): 36093.990548857757, date(16, 5, 2025): 36093.990548857757, date(17, 5, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "Partially fixed coupon",
        date(14, 4, 2025), date(16, 6, 2025), 0, False, 0, None, date(11, 6, 2025), date(14, 6, 2025),
        {
            date(14, 4, 2025): 0.0, date(15, 4, 2025): 1202.7777777778858, date(16, 4, 2025): 2414.0345586420867,
            date(17, 4, 2025): 3611.5457944463355, date(18, 4, 2025): 4811.9791799416953,
            date(19, 4, 2025): 6012.4125654370528, date(28, 5, 2025): 52812.944149152048,
            date(29, 5, 2025): 54022.074150490429, date(30, 5, 2025): 55231.349583297902,
            date(31, 5, 2025): 56440.988690997779, date(1, 6, 2025): 57650.627798697671,
            date(2, 6, 2025): 58860.266906397563, date(3, 6, 2025): 60070.197028672112,
            date(4, 6, 2025): 61280.272687407327, date(5, 6, 2025): 62490.493900104753,
            date(6, 6, 2025): 63700.860684274834, date(7, 6, 2025): 64911.518669761303,
            date(8, 6, 2025): 66122.176655245552, date(9, 6, 2025): 67332.83464073202,
            date(10, 6, 2025): 68543.783885914861, date(11, 6, 2025): 69754.878790140312,
            date(12, 6, 2025): 70966.119370929882, date(13, 6, 2025): 72177.505645807381,
            date(14, 6, 2025): 73389.183367278398, date(15, 6, 2025): 74600.861088749429,
            date(16, 6, 2025): 75812.538810220431, date(17, 6, 2025): 75812.538810220431,
            date(18, 6, 2025): 75812.538810220431, date(19, 6, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "Partially fixed coupon with 1d lockout",
        date(14, 4, 2025), date(16, 6, 2025), 0, False, 1, None, date(11, 6, 2025), date(14, 6, 2025),
        {
            date(14, 4, 2025): 0.0, date(15, 4, 2025): 1202.7777777778858, date(16, 4, 2025): 2414.0345586420867,
            date(17, 4, 2025): 3611.5457944463355, date(18, 4, 2025): 4811.9791799416953,
            date(19, 4, 2025): 6012.4125654370528, date(28, 5, 2025): 52812.944149152048,
            date(29, 5, 2025): 54022.074150490429, date(30, 5, 2025): 55231.349583297902,
            date(31, 5, 2025): 56440.988690997779, date(1, 6, 2025): 57650.627798697671,
            date(2, 6, 2025): 58860.266906397563, date(3, 6, 2025): 60070.197028672112,
            date(4, 6, 2025): 61280.272687407327, date(5, 6, 2025): 62490.493900104753,
            date(6, 6, 2025): 63700.860684274834, date(7, 6, 2025): 64911.518669761303,
            date(8, 6, 2025): 66122.176655245552, date(9, 6, 2025): 67332.83464073202,
            date(10, 6, 2025): 68543.783885914861, date(11, 6, 2025): 69754.878790140312,
            date(12, 6, 2025): 70966.119370929882, date(13, 6, 2025): 72177.505645807381,
            date(14, 6, 2025): 73389.037632296531, date(15, 6, 2025): 74600.569618785696,
            date(16, 6, 2025): 75812.101605274845, date(17, 6, 2025): 75812.101605274845,
            date(18, 6, 2025): 75812.101605274845, date(19, 6, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "Partially fixed coupon with 5d lockout",
        date(14, 4, 2025), date(16, 6, 2025), 0, False, 5, None, date(11, 6, 2025), date(19, 6, 2025),
        {
            date(14, 4, 2025): 0.0, date(15, 4, 2025): 1202.7777777778858, date(16, 4, 2025): 2414.0345586420867,
            date(17, 4, 2025): 3611.5457944463355, date(18, 4, 2025): 4811.9791799416953,
            date(19, 4, 2025): 6012.4125654370528, date(28, 5, 2025): 52812.944149152048,
            date(29, 5, 2025): 54022.074150490429, date(30, 5, 2025): 55231.349583297902,
            date(31, 5, 2025): 56440.988690997779, date(1, 6, 2025): 57650.627798697671,
            date(2, 6, 2025): 58860.266906397563, date(3, 6, 2025): 60070.197028672112,
            date(4, 6, 2025): 61280.272687407327, date(5, 6, 2025): 62490.493900104753,
            date(6, 6, 2025): 63700.860684274834, date(7, 6, 2025): 64911.518669761303,
            date(8, 6, 2025): 66122.176655245552, date(9, 6, 2025): 67332.83464073202,
            date(10, 6, 2025): 68543.929550799468, date(11, 6, 2025): 69755.170154954802,
            date(12, 6, 2025): 70966.556470726253, date(13, 6, 2025): 72178.088515641997,
            date(14, 6, 2025): 73389.766307232479, date(15, 6, 2025): 74601.44409882075,
            date(16, 6, 2025): 75813.121890411217, date(17, 6, 2025): 75813.121890411217,
            date(18, 6, 2025): 75813.121890411217, date(19, 6, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "partially fixed 5d lookback",
        date(23, 4, 2025), date(23, 6, 2025), 5, False, 0, None, None, None,
        {
            date(23, 4, 2025): 0.0, date(24, 4, 2025): 1211.111111110160, date(25, 4, 2025): 2408.478330246930,
            date(26, 4, 2025): 3608.767347644810, date(27, 4, 2025): 4809.056365047140,
            date(28, 4, 2025): 6009.345382445020, date(28, 5, 2025): 42072.0404553032,
            date(29, 5, 2025): 43263.1417778784, date(30, 5, 2025): 44451.5945829904,
            date(31, 5, 2025): 45640.1880216828, date(8, 6, 2025): 55246.0306584401,
            date(9, 6, 2025): 56455.3805639378, date(10, 6, 2025): 57665.0214144325,
            date(11, 6, 2025): 58874.8077665890, date(12, 6, 2025): 60084.7396379112,
            date(13, 6, 2025): 61294.8170459027, date(14, 6, 2025): 62505.1855855885,
            date(15, 6, 2025): 63715.5541252765, date(16, 6, 2025): 64925.9226649645,
            date(17, 6, 2025): 66136.5823947113, date(18, 6, 2025): 67347.3877486774,
            date(19, 6, 2025): 68558.3387443800, date(20, 6, 2025): 69769.2897400826,
            date(21, 6, 2025): 70980.5320542944, date(22, 6, 2025): 72191.7743685063,
            date(23, 6, 2025): 73403.0166827182, date(24, 6, 2025): 73403.0166827182,
            date(25, 6, 2025): 73403.0166827182, date(26, 6, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "partially fixed 5d lookback with obsshift",
        date(23, 4, 2025), date(23, 6, 2025), 5, True, 0, None, date(10, 6, 2025), date(21, 6, 2025),
        {
            date(23, 4, 2025): 0.0, date(24, 4, 2025): 1211.111111110160, date(25, 4, 2025): 2408.478330246930,
            date(26, 4, 2025): 3604.817199922560, date(27, 4, 2025): 4806.422933230080,
            date(28, 4, 2025): 6008.0286665376, date(29, 4, 2025): 7208.999619405480,
            date(28, 5, 2025): 42077.6147132629, date(29, 5, 2025): 43268.7166970069,
            date(30, 5, 2025): 44457.1701618179, date(31, 5, 2025): 45645.7642602892,
            date(8, 6, 2025): 55248.4485876401, date(9, 6, 2025): 56449.5018178061,
            date(10, 6, 2025): 57659.1082384094, date(11, 6, 2025): 58868.8643952469,
            date(12, 6, 2025): 60078.7700574061, date(13, 6, 2025): 61288.8250130815,
            date(14, 6, 2025): 62515.4436336153, date(15, 6, 2025): 63717.6637034925,
            date(16, 6, 2025): 64919.8837733697, date(17, 6, 2025): 66130.5341082391,
            date(18, 6, 2025): 67341.3329076791, date(19, 6, 2025): 68552.2800428873,
            date(20, 6, 2025): 69754.9516225870, date(21, 6, 2025): 70966.1922121385,
            date(22, 6, 2025): 72169.0090292934, date(23, 6, 2025): 73371.8258464483,
            date(24, 6, 2025): 73371.8258464483, date(25, 6, 2025): 73371.8258464483, date(26, 6, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "partially fixed 5d lookback with 4d lockout",
        date(23, 4, 2025), date(23, 6, 2025), 5, False, 5, None, None, None,
        {
            date(23, 4, 2025): 0.0, date(24, 4, 2025): 1211.111111110160, date(25, 4, 2025): 2408.478330246930,
            date(26, 4, 2025): 3608.767347644810, date(27, 4, 2025): 4809.056365047140,
            date(28, 4, 2025): 6009.345382445020, date(28, 5, 2025): 42072.0404553032,
            date(29, 5, 2025): 43263.1417778784, date(30, 5, 2025): 44451.5945829904,
            date(31, 5, 2025): 45640.1880216828, date(8, 6, 2025): 55246.0306584401,
            date(9, 6, 2025): 56455.3805639378, date(10, 6, 2025): 57665.0214144325,
            date(11, 6, 2025): 58874.8077665890, date(12, 6, 2025): 60084.7396379112,
            date(13, 6, 2025): 61294.8170459027, date(14, 6, 2025): 62505.0400080696,
            date(15, 6, 2025): 63715.2629702364, date(16, 6, 2025): 64925.4859324033,
            date(17, 6, 2025): 66136.1456096188, date(18, 6, 2025): 67346.9509110469,
            date(19, 6, 2025): 68557.9018542048, date(20, 6, 2025): 69768.8527973628,
            date(21, 6, 2025): 70980.0950590167, date(22, 6, 2025): 72191.3373206706,
            date(23, 6, 2025): 73402.5795823268, date(24, 6, 2025): 73402.5795823268,
            date(25, 6, 2025): 73402.5795823268, date(26, 6, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "partially fixed 5d lookback with obsshift and 4d lockout",
        date(23, 4, 2025), date(23, 6, 2025), 5, True, 4, None, date(10, 6, 2025), date(26, 6, 2025),
        {
            date(23, 4, 2025): 0.0, date(24, 4, 2025): 1211.111111110160, date(25, 4, 2025): 2408.478330246930,
            date(26, 4, 2025): 3604.817199922560, date(27, 4, 2025): 4806.422933230080,
            date(28, 4, 2025): 6008.0286665376, date(29, 4, 2025): 7208.999619405480,
            date(28, 5, 2025): 42077.6147132629, date(29, 5, 2025): 43268.7166970069,
            date(30, 5, 2025): 44457.1701618179, date(31, 5, 2025): 45645.7642602892,
            date(8, 6, 2025): 55248.4485876401, date(9, 6, 2025): 56449.5018178061,
            date(10, 6, 2025): 57659.1082384094, date(11, 6, 2025): 58868.8643952469,
            date(12, 6, 2025): 60078.7700574061, date(13, 6, 2025): 61288.8250130815,
            date(14, 6, 2025): 62515.4436336153, date(15, 6, 2025): 63717.6637034925,
            date(16, 6, 2025): 64919.8837733697, date(17, 6, 2025): 66130.6771547586,
            date(18, 6, 2025): 67341.6191264041, date(19, 6, 2025): 68552.7095548175,
            date(20, 6, 2025): 69755.3886698143, date(21, 6, 2025): 70966.7750118714,
            date(22, 6, 2025): 72169.6017069879, date(23, 6, 2025): 73372.4284021044,
            date(24, 6, 2025): 73372.4284021044, date(25, 6, 2025): 73372.4284021044, date(26, 6, 2025): 0.0,
        },
    ),
    _AccrualCase(
        "floating starts on holiday",
        date(26, 3, 2027), date(28, 6, 2027), 0, False, 0, None, None, None,
        {
            date(26, 3, 2027): 0.0, date(27, 3, 2027): 1203.0671590612662,
            date(28, 3, 2027): 2 * 1203.0671590612662, date(29, 3, 2027): 3 * 1203.0671590612662,
            date(30, 3, 2027): 4812.4857244213899, date(31, 3, 2027): 6015.914708716874,
            date(25, 6, 2027): 110054.18406154988, date(26, 6, 2027): 111270.41832775576,
            date(27, 6, 2027): 112486.65259396384, date(28, 6, 2027): 113702.88686016972,
            date(29, 6, 2027): 113702.88686016972, date(30, 6, 2027): 113702.88686016972, date(1, 7, 2027): 0.0,
        },
    ),
    _AccrualCase(
        "floating ends on holiday",
        date(26, 2, 2027), date(26, 3, 2027), 0, False, 1, None, date(25, 3, 2027), date(26, 3, 2027),
        {
            date(25, 3, 2027): 32527.788409235647, date(26, 3, 2027): 33734.551129034335, date(31, 3, 2027): 0.0,
        },
    ),
]


def test_interest_calculated_accrual_date_fixing_holiday_accruals() -> None:
    common = _CommonVars(date(29, MAY, 2025))
    common.forecast_curve.link_to(flat_rate(0.0433, Actual360()))
    common.sofr.clear_fixings()
    common.sofr.add_fixings(_SOFR_FIXINGS.keys(), _SOFR_FIXINGS.values())
    fed_calendar = UnitedStates(UnitedStates.Market.FederalReserve)

    def coupon(case: _AccrualCase, telescopic: bool) -> OvernightIndexedCoupon:
        return common.coupon(
            case.start, case.end, case.lookback_days, case.lockout_days, case.observation_shift, telescopic,
            RateAveraging.Compound, fed_calendar.advance(case.end, 2, TimeUnit.Days), 10000000.0,
            common.sofr.day_counter() if case.day_counter is None else case.day_counter,
        )

    checks = Checks()
    telescopic_cases = 0
    for case in _ACCRUAL_CASES:
        plain = coupon(case, False)
        for accrual_date, expected in case.accruals.items():
            checks.close(plain.accrued_amount(accrual_date), expected, 1e-8, case.name, accrual_date)
        if plain.can_apply_telescopic_formula():
            telescopic_cases += 1
            telescopic = coupon(case, True)
            lower, upper = case.telescopic_lower_cut, case.telescopic_upper_cut
            for accrual_date, expected in case.accruals.items():
                if lower is None or upper is None or accrual_date < lower or accrual_date >= upper:
                    calculated = telescopic.accrued_amount(accrual_date)
                    checks.close(calculated, expected, 1e-8, case.name, "telescopic", accrual_date)
    assert telescopic_cases > 0
    checks.done()


# --- curves, ex-coupon dates and other periods for the rate --------------------


def test_error_when_curve_null_or_too_narrow() -> None:
    common = _CommonVars(date(26, MAR, 2026))
    coupon = common.coupon(
        date(31, MAR, 2026), date(31, MAR, 2027), 0, 0, False, True, RateAveraging.Compound, date(2, APR, 2027), 1.0
    )
    with pytest.raises(LibraryException, match="null term structure set to this instance"):
        coupon.rate()

    def curve(end: Date, extrapolate: bool = False) -> DiscountCurve:
        result = DiscountCurve([common.today, end], [1.0, 0.9], Actual360())
        if extrapolate:
            result.enable_extrapolation()
        return result

    common.forecast_curve.link_to(curve(coupon.accrual_end_date() - 1))
    with pytest.raises(LibraryException, match=re.escape("coupon requires a range")):
        coupon.rate()
    common.forecast_curve.link_to(curve(coupon.accrual_end_date()))
    coupon.rate()
    common.forecast_curve.link_to(curve(coupon.accrual_end_date() - 1, True))
    coupon.rate()


def _ex_coupon(ex_coupon_date: Date) -> OvernightIndexedCoupon:
    common = _CommonVars(date(26, MAR, 2026))
    common.forecast_curve.link_to(flat_rate(0.04, Actual360()))
    return common.coupon(
        date(31, MAR, 2026), date(31, MAR, 2027), 0, 0, False, True, RateAveraging.Compound, date(2, APR, 2027),
        100.0, None, None, None, ex_coupon_date,
    )


def test_ex_coupon_accrued_amount_around_accrual_end_date() -> None:
    ex_coupon_date = date(27, MAR, 2027)
    coupon = _ex_coupon(ex_coupon_date)
    assert coupon.trading_ex_coupon(ex_coupon_date)
    checks = Checks()
    for day, expected, tolerance in (
        (date(27, MAR, 2027), -0.0445, 1e-5),
        (date(30, MAR, 2027), -0.01134, 1e-5),
        (date(31, MAR, 2027), 0.0, 1e-12),
        (date(1, APR, 2027), 0.0, 1e-12),
    ):
        checks.close(coupon.accrued_amount(day), expected, tolerance, "accrued amount at", day)
    checks.done()


def test_accrued_amount_ex_coupon_date_after_accrual_end_date() -> None:
    """The ex-coupon date is before the payment: the average rate handles dates after the last interest date."""
    ex_coupon_date = date(1, APR, 2027)
    coupon = _ex_coupon(ex_coupon_date)
    assert coupon.trading_ex_coupon(ex_coupon_date)
    assert abs(coupon.accrued_amount(ex_coupon_date)) <= 1e-12


def test_accrued_amount_in_advance() -> None:
    common = _CommonVars(date(21, APR, 2026))
    common.forecast_curve.link_to(flat_rate(0.04, Actual360()))
    in_advance = common.coupon(
        date(23, APR, 2027), date(23, APR, 2028), 0, 0, False, True, RateAveraging.Compound, date(25, APR, 2028),
        10000000.0, None, date(23, APR, 2026), date(23, APR, 2027),
    )
    in_arrears = common.coupon(
        in_advance.rate_computation_start_date(), in_advance.rate_computation_end_date(), 0, 0, False, True,
        RateAveraging.Compound, None, 10000000.0,
    )
    assert in_advance.interest_dates() == in_arrears.interest_dates()
    assert in_advance.value_dates() == in_arrears.value_dates()

    checks = Checks()
    checks.close(in_advance.rate(), in_arrears.rate(), 1e-12, "swaplet rate")
    start, end = in_advance.accrual_start_date(), in_advance.accrual_end_date()
    one_day = in_advance.rate() / 360.0 * in_advance.nominal()
    total = in_advance.amount()
    expected = {
        common.today: 0.0,
        **{start + i: i * one_day for i in range(4)},
        end - 1: total - one_day,
        **{end + i: total for i in range(3)},
        in_advance.date() + 1: 0.0,
    }
    for day, amount in expected.items():
        checks.close(in_advance.accrued_amount(day), amount, 1e-12, "accrued amount at", day)
    checks.done()


def test_rate_computation_start_date_fixing_holiday() -> None:
    common = _CommonVars(date(16, APR, 2025))
    sofr = common.sofr
    common.forecast_curve.link_to(flat_rate(0.04, Actual360()))
    coupon = common.coupon(
        date(21, APR, 2025), date(21, APR, 2026), 0, 0, False, True, RateAveraging.Compound, date(23, APR, 2026),
        10000000.0, None, date(18, APR, 2025), date(20, APR, 2026),
    )
    assert sofr.fixing_calendar().is_holiday(coupon.rate_computation_start_date())
    accrued = (
        (
            (1.0 + sofr.fixing(date(17, APR, 2025)) * 3.0 / 360.0)
            * (1.0 + sofr.fixing(date(21, APR, 2025)) / 360.0)
            - 1.0
        )
        / 4.0
        * coupon.nominal()
    )
    start = coupon.accrual_start_date()
    checks = Checks()
    checks.close(coupon.accrued_amount(common.today), 0.0, 1e-12, "accrued amount today")
    checks.close(coupon.accrued_amount(start), 0.0, 1e-12, "accrued amount at the start")
    checks.close(coupon.accrued_amount(start + 1), accrued, 1e-8, "accrued amount after a day")
    checks.done()


def test_overnight_leg_weekend_stub() -> None:
    common = _CommonVars(date(16, APR, 2025))
    common.forecast_curve.link_to(flat_rate(0.04, Actual360()))
    friday, saturday, monday = date(27, MAR, 2026), date(28, MAR, 2026), date(30, MAR, 2026)
    notional = 10000000.0
    leg = OvernightLeg(Schedule([friday, saturday, monday]), common.sofr).with_notionals(notional).build()
    assert len(leg) == 2
    one_day = common.sofr.fixing(friday) / 360.0 * notional
    checks = Checks()
    for day, expected in (
        (friday, 0.0),
        (saturday, one_day),
        (date(29, MAR, 2026), one_day),
        (monday, 2.0 * one_day),
        (date(31, MAR, 2026), 0.0),
    ):
        checks.close(CashFlows.accrued_amount(leg, True, day), expected, 1e-8, "accrued amount at", day)
    checks.done()
