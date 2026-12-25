"""The ex-coupon arguments that most bonds hand to their leg."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Self

from pquantlib.time.calendar import EmptyCalendar

if TYPE_CHECKING:
    from pquantlib.time.business_day_convention import BusinessDayConvention
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.period import Period


class _Leg(Protocol):
    def with_ex_coupon_period(
        self,
        period: Period,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool = ...,
    ) -> Self: ...


def with_ex_coupon[L: _Leg](
    leg: L,
    period: Period | None,
    calendar: Calendar | None,
    convention: BusinessDayConvention,
    end_of_month: bool,
    default_calendar: Calendar | None = None,
) -> L:
    """The leg with an ex-coupon period, or as it is when the period is ``None`` or zero.

    Legs of floating-rate coupons take the calendar of the schedule when they get none:
    pass it as ``default_calendar``. The others refuse to count business days without one.
    """
    if period is None or period.length == 0:
        return leg
    if calendar is None or calendar.empty():
        calendar = default_calendar if default_calendar is not None else EmptyCalendar()
    return leg.with_ex_coupon_period(period, calendar, convention, end_of_month)


__all__ = ["with_ex_coupon"]
