"""FixedRateBond — bond with fixed-rate coupons from a Schedule.

# C++ parity: ql/instruments/bonds/fixedratebond.{hpp,cpp} (v1.43).
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib import qassert
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.instruments.bond import Bond
from pquantlib.instruments.bonds.ex_coupon import with_ex_coupon
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule


class FixedRateBond(Bond):
    """Fixed-rate bond.

    # C++ parity: fixedratebond.cpp:31-69.

    Constructor parameters mirror the C++ signature; ``redemption``
    defaults to 100 (par).
    """

    def __init__(
        self,
        settlement_days: int,
        face_amount: float,
        schedule: Schedule,
        coupons: Sequence[float],
        accrual_day_counter: DayCounter,
        payment_convention: BusinessDayConvention = BusinessDayConvention.Following,
        redemption: float = 100.0,
        issue_date: Date | None = None,
        payment_calendar: Calendar | None = None,
        ex_coupon_period: Period | None = None,
        ex_coupon_calendar: Calendar | None = None,
        ex_coupon_convention: BusinessDayConvention = BusinessDayConvention.Unadjusted,
        ex_coupon_end_of_month: bool = False,
        first_period_day_counter: DayCounter | None = None,
    ) -> None:
        calendar = (
            schedule.calendar
            if payment_calendar is None or payment_calendar.empty()
            else payment_calendar
        )
        Bond.__init__(self, settlement_days, calendar, issue_date)

        self._frequency: Frequency = (
            schedule.tenor.frequency() if schedule.has_tenor() else Frequency.NoFrequency
        )
        self._day_counter: DayCounter = accrual_day_counter
        self._first_period_day_counter: DayCounter | None = first_period_day_counter

        self._maturity_date = schedule.end_date

        leg = (
            FixedRateLeg(schedule)
            .with_notionals(face_amount)
            .with_coupon_rates(coupons, accrual_day_counter)
            .with_payment_calendar(calendar)
            .with_payment_adjustment(payment_convention)
        )
        if first_period_day_counter is not None:
            leg = leg.with_first_period_day_counter(first_period_day_counter)
        self._cashflows = with_ex_coupon(
            leg,
            ex_coupon_period,
            ex_coupon_calendar,
            ex_coupon_convention,
            ex_coupon_end_of_month,
        ).build()

        self._add_redemptions_to_cashflows([redemption])

        qassert.require(len(self._cashflows) > 0, "bond with no cashflows!")
        qassert.require(len(self._redemptions) == 1, "multiple redemptions created")

    # ----- inspectors mirror C++ inline getters -----

    def frequency(self) -> Frequency:
        return self._frequency

    def day_counter(self) -> DayCounter:
        return self._day_counter

    def first_period_day_counter(self) -> DayCounter | None:
        return self._first_period_day_counter


__all__ = ["FixedRateBond"]
