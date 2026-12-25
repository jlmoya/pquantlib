"""Business252 — business/252 day counter (calendar-dependent).

# C++ parity: ql/time/daycounters/business252.hpp + business252.cpp (v1.43).

day_count counts business days between d1 and d2 against the supplied
calendar. year_fraction = day_count / 252.

As in C++ the business days of whole months and years are counted once for
every calendar name and then kept, also when holidays are added later.
"""

from __future__ import annotations

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.brazil import Brazil
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_BUSINESS_DAYS_PER_YEAR: float = 252.0

_monthly_figures: dict[str, dict[tuple[int, int], int]] = {}
_yearly_figures: dict[str, dict[int, int]] = {}


def _first(year: int, month: int) -> Date:
    return Date.from_ymd(1, Month(month), year)


def _first_of_next(year: int, month: int) -> Date:
    return _first(year + 1, 1) if month == 12 else _first(year, month + 1)


class Business252(DayCounter):
    def __init__(self, calendar: Calendar | None = None) -> None:
        super().__init__()
        self._calendar: Calendar = Brazil() if calendar is None else calendar

    def name(self) -> str:
        return f"Business/252({self._calendar.name()})"

    def day_count(self, d1: Date, d2: Date) -> int:
        y1, m1, y2, m2 = d1.year(), int(d1.month()), d2.year(), int(d2.month())
        if (y1, m1) == (y2, m2) or d1 >= d2:
            return self._days_between(d1, d2)
        total = self._days_between(d1, _first_of_next(y1, m1))
        if y1 == y2:
            total += sum(self._month(y1, m) for m in range(m1 + 1, m2))
        else:
            total += sum(self._month(y1, m) for m in range(m1 + 1, 13))
            total += sum(self._year(y) for y in range(y1 + 1, y2))
            total += sum(self._month(y2, m) for m in range(1, m2))
        return total + self._days_between(_first(y2, m2), d2)

    def year_fraction(
        self,
        d1: Date,
        d2: Date,
        ref_period_start: Date | None = None,
        ref_period_end: Date | None = None,
    ) -> float:
        _ = (ref_period_start, ref_period_end)
        return self.day_count(d1, d2) / _BUSINESS_DAYS_PER_YEAR

    def _days_between(self, d1: Date, d2: Date) -> int:
        return self._calendar.business_days_between(d1, d2, include_first=True, include_last=False)

    def _month(self, year: int, month: int) -> int:
        figures = _monthly_figures.setdefault(self._calendar.name(), {})
        if (year, month) not in figures:
            figures[year, month] = self._days_between(_first(year, month), _first_of_next(year, month))
        return figures[year, month]

    def _year(self, year: int) -> int:
        figures = _yearly_figures.setdefault(self._calendar.name(), {})
        if year not in figures:
            figures[year] = sum(self._month(year, m) for m in range(1, 13))
        return figures[year]


__all__ = ["Business252"]
