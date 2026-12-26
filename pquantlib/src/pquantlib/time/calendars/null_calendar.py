"""NullCalendar — every day is a business day, no weekends.

# C++ parity: ql/time/calendars/nullcalendar.hpp (v1.42.1).
"""

from __future__ import annotations

from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.time_unit import TimeUnit
from pquantlib.time.weekday import Weekday


class NullCalendar(Calendar):
    """Every day is a business day. Used for theoretical-calculation tests."""

    _shares_holidays = False

    def name(self) -> str:
        return "Null"

    def _is_weekend(self, w: Weekday) -> bool:
        _ = w
        return False

    def _is_business_day(self, d: Date) -> bool:
        _ = d
        return True

    def advance(
        self,
        d: Date,
        n: int,
        unit: TimeUnit,
        convention: BusinessDayConvention = BusinessDayConvention.Following,
        end_of_month: bool = False,
    ) -> Date:
        # Without added holidays every day counts, and the date is there without a walk over the days
        # between; the walk is left for the dates that do not exist, where it finds the error.
        if (
            unit == TimeUnit.Days
            and d != Date()
            and not self._changes.added
            and Date.min_date().serial <= d.serial + n <= Date.max_date().serial
        ):
            return Date(d.serial + n)
        return super().advance(d, n, unit, convention, end_of_month)
