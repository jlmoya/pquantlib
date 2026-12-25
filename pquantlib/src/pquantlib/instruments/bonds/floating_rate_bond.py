"""FloatingRateBond — IBOR-indexed floating-rate bond.

# C++ parity: ql/instruments/bonds/floatingratebond.{hpp,cpp} (v1.43).

A leg with caps or floors, or with fixings in arrears, comes without a coupon
pricer: give it one with ``set_coupon_pricer`` before the bond is priced.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.instruments.bond import Bond
from pquantlib.instruments.bonds.ex_coupon import with_ex_coupon
from pquantlib.patterns.observer import observe
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.schedule import Schedule

if TYPE_CHECKING:
    from pquantlib.termstructures.protocols import IborIndexProtocol
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.period import Period


class FloatingRateBond(Bond):
    """Floating-rate (IBOR-indexed) bond.

    # C++ parity: floatingratebond.cpp:30-73.
    """

    def __init__(
        self,
        settlement_days: int,
        face_amount: float,
        schedule: Schedule,
        ibor_index: IborIndexProtocol,
        accrual_day_counter: DayCounter,
        payment_convention: BusinessDayConvention = BusinessDayConvention.Following,
        fixing_days: int | None = None,
        gearings: float | Sequence[float] = 1.0,
        spreads: float | Sequence[float] = 0.0,
        caps: Sequence[float] | None = None,
        floors: Sequence[float] | None = None,
        in_arrears: bool = False,
        redemption: float = 100.0,
        issue_date: Date | None = None,
        ex_coupon_period: Period | None = None,
        ex_coupon_calendar: Calendar | None = None,
        ex_coupon_convention: BusinessDayConvention = BusinessDayConvention.Unadjusted,
        ex_coupon_end_of_month: bool = False,
        fixing_convention: BusinessDayConvention = BusinessDayConvention.Preceding,
    ) -> None:
        Bond.__init__(self, settlement_days, schedule.calendar, issue_date)
        self._maturity_date = schedule.end_date

        leg = (
            IborLeg(schedule, ibor_index)
            .with_notionals(face_amount)
            .with_payment_day_counter(accrual_day_counter)
            .with_payment_adjustment(payment_convention)
            .with_gearings(gearings)
            .with_spreads(spreads)
            .with_caps(caps or ())
            .with_floors(floors or ())
            .in_arrears(in_arrears)
            .with_fixing_convention(fixing_convention)
        )
        if fixing_days is not None:
            leg = leg.with_fixing_days(fixing_days)
        self._cashflows = with_ex_coupon(
            leg,
            ex_coupon_period,
            ex_coupon_calendar,
            ex_coupon_convention,
            ex_coupon_end_of_month,
            default_calendar=schedule.calendar,
        ).build()

        self._add_redemptions_to_cashflows([redemption])

        qassert.require(len(self._cashflows) > 0, "bond with no cashflows!")
        qassert.require(len(self._redemptions) == 1, "multiple redemptions created")

        observe(self, ibor_index)


__all__ = ["FloatingRateBond"]
