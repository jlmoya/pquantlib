"""Coupons with several resets, compounded or averaged, against a leg with one coupon for each reset.

# C++ parity: test-suite/multipleresetscoupons.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.multiple_resets_coupon import (
    AveragingMultipleResetsPricer,
    CompoundingMultipleResetsPricer,
    MultipleResetsCoupon,
    MultipleResetsLeg,
)
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor1M
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate
from ._tools import AUG, FEB, JAN, MAR, Checks, date, days, months, set_evaluation_date

_MODIFIED = BusinessDayConvention.ModifiedFollowing
_TOLERANCE = 1.0e-14


class _CommonVars:
    def __init__(self) -> None:
        self.calendar = Euribor1M().fixing_calendar()
        self.today = self.calendar.adjust(date(15, MAR, 2021))
        set_evaluation_date(self.today)
        self.curve = flat_rate(0.007, Actual365Fixed(), self.today)
        self.euribor = Euribor1M(self.curve)
        self.euribor.add_fixing(date(13, JAN, 2021), 0.0077)
        self.euribor.add_fixing(date(11, FEB, 2021), 0.0075)
        self.euribor.add_fixing(date(11, MAR, 2021), 0.0073)

    def schedule(self, start: Date, end: Date) -> Schedule:
        return (
            MakeSchedule()
            .from_date(start)
            .to(end)
            .with_tenor(self.euribor.tenor())
            .with_calendar(self.calendar)
            .with_convention(self.euribor.business_day_convention())
            .build()
        )

    def growth(self, schedule: Schedule, spread: float) -> list[float]:
        """Accrual time multiplied by the fixing and the spread, for the coupons of a leg on the same schedule."""
        leg = (
            IborLeg(schedule, self.euribor)
            .with_notionals(1.0)
            .with_spreads(spread)
            .with_ex_coupon_period(days(2), self.calendar, _MODIFIED)
            .with_payment_lag(1)
            .with_fixing_days(self.euribor.fixing_days())
            .build()
        )
        result: list[float] = []
        for coupon in leg:
            assert isinstance(coupon, IborCoupon)
            fixing = self.euribor.fixing(coupon.fixing_date())
            result.append(coupon.accrual_period() * (fixing + coupon.spread()))
        return result

    def coupon(self, schedule: Schedule, rate_spread: float, averaging: RateAveraging) -> MultipleResetsCoupon:
        convention = self.euribor.business_day_convention()
        payment_date = self.calendar.advance(schedule.back(), 1, TimeUnit.Days, convention)
        coupon = MultipleResetsCoupon(
            payment_date,
            1.0,
            schedule,
            self.euribor.fixing_days(),
            self.euribor,
            rate_spread=rate_spread,
            ex_coupon_date=self.calendar.advance(payment_date, -2, TimeUnit.Days, convention),
        )
        compound = averaging == RateAveraging.Compound
        coupon.set_pricer(CompoundingMultipleResetsPricer() if compound else AveragingMultipleResetsPricer())
        return coupon

    def leg(self) -> MultipleResetsLeg:
        return (
            MultipleResetsLeg(self.schedule(date(18, MAR, 2021), date(18, MAR, 2031)), self.euribor, 6)
            .with_notionals(1.0)
            .with_ex_coupon_period(days(2), self.calendar, _MODIFIED)
            .with_payment_lag(1)
            .with_fixing_days(2)
            .with_rate_spreads(0.0)
            .with_coupon_spreads(0.0)
            .with_averaging_method(RateAveraging.Compound)
        )


def test_compounded_coupon_with_multiple_resets() -> None:
    common = _CommonVars()
    start = common.today - months(2)
    schedule = common.schedule(start, start + months(6))
    spread = 0.001
    compound = 1.0
    for growth in common.growth(schedule, spread):
        compound *= 1.0 + growth
    checks = Checks()
    amount = common.coupon(schedule, spread, RateAveraging.Compound).amount()
    checks.close(amount, compound - 1.0, _TOLERANCE, "compounded coupon")
    checks.done()


def test_averaged_coupon_with_multiple_resets() -> None:
    common = _CommonVars()
    start = common.today - months(2)
    schedule = common.schedule(start, start + months(6))
    spread = 0.001
    expected = 0.0
    for growth in common.growth(schedule, spread):
        expected += growth
    checks = Checks()
    amount = common.coupon(schedule, spread, RateAveraging.Simple).amount()
    checks.close(amount, expected, _TOLERANCE, "averaged coupon")
    checks.done()


def test_ex_coupon_cash_flow() -> None:
    common = _CommonVars()
    start = common.calendar.advance(common.today, -6, TimeUnit.Months)
    end = common.today
    coupon = MultipleResetsCoupon(
        common.calendar.advance(end, 2, TimeUnit.Days),
        1.0,
        common.schedule(start, end),
        2,
        common.euribor,
        ex_coupon_date=common.calendar.advance(end, -2, TimeUnit.Days),
    )
    coupon.set_pricer(CompoundingMultipleResetsPricer())
    checks = Checks()
    npv = CashFlows.npv_curve([coupon], common.curve, False, common.today, common.today)
    checks.close(npv, 0.0, _TOLERANCE, "value of a coupon that has gone ex-coupon")
    checks.done()


def test_multiple_resets_leg_consistency_checks() -> None:
    common = _CommonVars()
    n = len(common.leg().build())
    for wrong in (
        common.leg().with_notionals([]),
        common.leg().with_notionals([1.0] * (n + 1)),
        common.leg().with_fixing_days([2] * (n + 1)),
        common.leg().with_gearings(0.0),
        common.leg().with_gearings([1.0] * (n + 1)),
        common.leg().with_coupon_spreads([0.0] * (n + 1)),
        common.leg().with_rate_spreads([0.0] * (n + 1)),
    ):
        with pytest.raises(LibraryException):
            wrong.build()


def test_multiple_resets_leg_regression() -> None:
    """Each coupon has as many fixing dates as resets."""
    schedule = (
        MakeSchedule()
        .from_date(date(1, AUG, 2024))
        .to(date(1, AUG, 2025))
        .with_frequency(Frequency.Monthly)
        .with_calendar(TARGET())
        .build()
    )
    leg = (
        MultipleResetsLeg(schedule, Euribor1M(), 3)
        .with_notionals(100.0)
        .with_averaging_method(RateAveraging.Compound)
        .build()
    )
    checks = Checks()
    for coupon in leg:
        assert isinstance(coupon, MultipleResetsCoupon)
        checks.equal(len(coupon.fixing_dates()), 3, "number of fixing dates of the coupon paid on", coupon.date())
    checks.done()
