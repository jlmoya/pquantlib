"""Period — integer length * TimeUnit.

# C++ parity: ql/time/period.hpp + ql/time/period.cpp (v1.44.1).

The Python port is a frozen, slotted dataclass over
``(length: int, units: TimeUnit)``. Its relations are the C++ ones, not the
field-by-field ones a dataclass would generate. Mutation operations on the C++
class (``+=``, ``-=``, ``*=``, ``normalize()``) become methods that
return new ``Period`` instances; classmethod ``from_frequency`` mirrors
the C++ ``explicit Period(Frequency)`` constructor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, NoReturn

from pquantlib import qassert
from pquantlib.time.frequency import Frequency
from pquantlib.time.time_unit import TimeUnit

_DAYS_PER_WEEK: Final[int] = 7
_MONTHS_PER_YEAR: Final[int] = 12

_SHORT_UNITS: Final[dict[TimeUnit, str]] = {
    TimeUnit.Hours: "h",
    TimeUnit.Minutes: "m",
    TimeUnit.Seconds: "s",
    TimeUnit.Days: "D",
    TimeUnit.Weeks: "W",
    TimeUnit.Months: "M",
    TimeUnit.Years: "Y",
}
_LONG_UNITS: Final[dict[TimeUnit, str]] = {
    TimeUnit.Days: "day",
    TimeUnit.Weeks: "week",
    TimeUnit.Months: "month",
    TimeUnit.Years: "year",
}
# The units period.cpp converts between; it knows the shorter ones only when printing.
_CALENDAR_UNITS: Final[frozenset[TimeUnit]] = frozenset(_LONG_UNITS)


def _unknown_unit(u: TimeUnit) -> NoReturn:
    qassert.fail(f"unknown time unit ({int(u)})")


@dataclass(frozen=True, slots=True, eq=False)
class Period:
    """A signed integer length of one ``TimeUnit``."""

    length: int = 0
    units: TimeUnit = TimeUnit.Days

    # --- alternate constructor ------------------------------------------------

    @classmethod
    def from_frequency(cls, f: Frequency) -> Period:
        """Mirrors C++ ``explicit Period(Frequency)`` (ql/time/period.cpp)."""
        if f == Frequency.NoFrequency:
            return cls(0, TimeUnit.Days)
        if f == Frequency.Once:
            return cls(0, TimeUnit.Years)
        if f == Frequency.Annual:
            return cls(1, TimeUnit.Years)
        if f in (
            Frequency.Semiannual,
            Frequency.EveryFourthMonth,
            Frequency.Quarterly,
            Frequency.Bimonthly,
            Frequency.Monthly,
        ):
            return cls(_MONTHS_PER_YEAR // int(f), TimeUnit.Months)
        if f in (Frequency.EveryFourthWeek, Frequency.Biweekly, Frequency.Weekly):
            return cls(52 // int(f), TimeUnit.Weeks)
        if f == Frequency.Daily:
            return cls(1, TimeUnit.Days)
        if f == Frequency.OtherFrequency:
            qassert.fail("unknown frequency")
        qassert.fail(f"unknown frequency ({int(f)})")

    # --- inverse: Period → Frequency -----------------------------------------

    def frequency(self) -> Frequency:
        """Mirrors C++ ``Period::frequency() const``."""
        length = abs(self.length)
        if length == 0:
            if self.units == TimeUnit.Years:
                return Frequency.Once
            return Frequency.NoFrequency
        if self.units == TimeUnit.Years:
            return Frequency.Annual if length == 1 else Frequency.OtherFrequency
        if self.units == TimeUnit.Months:
            if _MONTHS_PER_YEAR % length == 0 and length <= _MONTHS_PER_YEAR:
                return Frequency(_MONTHS_PER_YEAR // length)
            return Frequency.OtherFrequency
        if self.units == TimeUnit.Weeks:
            if length == 1:
                return Frequency.Weekly
            if length == 2:
                return Frequency.Biweekly
            if length == 4:
                return Frequency.EveryFourthWeek
            return Frequency.OtherFrequency
        if self.units == TimeUnit.Days:
            return Frequency.Daily if length == 1 else Frequency.OtherFrequency
        _unknown_unit(self.units)

    # --- normalize -----------------------------------------------------------

    def normalized(self) -> Period:
        """Return the canonical-form Period (mirrors C++ ``Period::normalized``)."""
        if self.length == 0:
            return Period(0, TimeUnit.Days)
        if self.units == TimeUnit.Months and self.length % _MONTHS_PER_YEAR == 0:
            return Period(self.length // _MONTHS_PER_YEAR, TimeUnit.Years)
        if self.units == TimeUnit.Days and self.length % _DAYS_PER_WEEK == 0:
            return Period(self.length // _DAYS_PER_WEEK, TimeUnit.Weeks)
        if self.units in (TimeUnit.Weeks, TimeUnit.Years, TimeUnit.Months, TimeUnit.Days):
            return self
        _unknown_unit(self.units)

    # --- arithmetic ----------------------------------------------------------

    def __neg__(self) -> Period:
        return Period(-self.length, self.units)

    def __add__(self, other: Period) -> Period:
        if self.length == 0:
            return Period(other.length, other.units)
        if self.units == other.units:
            return Period(self.length + other.length, self.units)
        a, b = self.units, other.units
        if a not in _CALENDAR_UNITS:
            _unknown_unit(a)
        if b not in _CALENDAR_UNITS:
            _unknown_unit(b)
        if a == TimeUnit.Years and b == TimeUnit.Months:
            return Period(self.length * _MONTHS_PER_YEAR + other.length, TimeUnit.Months)
        if a == TimeUnit.Months and b == TimeUnit.Years:
            return Period(self.length + other.length * _MONTHS_PER_YEAR, TimeUnit.Months)
        if a == TimeUnit.Weeks and b == TimeUnit.Days:
            return Period(self.length * _DAYS_PER_WEEK + other.length, TimeUnit.Days)
        if a == TimeUnit.Days and b == TimeUnit.Weeks:
            return Period(self.length + other.length * _DAYS_PER_WEEK, TimeUnit.Days)
        qassert.require(other.length == 0, f"impossible addition between {self} and {other}")
        return self

    def __sub__(self, other: Period) -> Period:
        return self + (-other)

    def __mul__(self, n: int) -> Period:
        return Period(self.length * n, self.units)

    def __rmul__(self, n: int) -> Period:
        return self.__mul__(n)

    def __floordiv__(self, n: int) -> Period:
        """Integer division mirroring C++ ``operator/=``.

        Keeps original units when ``length % n == 0``; otherwise converts to a
        finer unit (Years → Months, Weeks → Days) and retries.
        """
        qassert.require(n != 0, "cannot be divided by zero")
        if self.length % n == 0:
            return Period(self.length // n, self.units)
        units = self.units
        length = self.length
        if units == TimeUnit.Years:
            length *= _MONTHS_PER_YEAR
            units = TimeUnit.Months
        elif units == TimeUnit.Weeks:
            length *= _DAYS_PER_WEEK
            units = TimeUnit.Days
        qassert.require(length % n == 0, f"{self} cannot be divided by {n}")
        return Period(length // n, units)

    # --- ordering ------------------------------------------------------------

    def __lt__(self, other: Period) -> bool:
        # Special cases for zero-length periods
        if self.length == 0:
            return other.length > 0
        if other.length == 0:
            return self.length < 0

        # Exact comparisons (same units, or convertible Years/Months, Weeks/Days)
        if self.units == other.units:
            return self.length < other.length
        if self.units == TimeUnit.Months and other.units == TimeUnit.Years:
            return self.length < _MONTHS_PER_YEAR * other.length
        if self.units == TimeUnit.Years and other.units == TimeUnit.Months:
            return _MONTHS_PER_YEAR * self.length < other.length
        if self.units == TimeUnit.Days and other.units == TimeUnit.Weeks:
            return self.length < _DAYS_PER_WEEK * other.length
        if self.units == TimeUnit.Weeks and other.units == TimeUnit.Days:
            return _DAYS_PER_WEEK * self.length < other.length

        # Inexact comparisons (convert to days using min/max bounds)
        a_min, a_max = _days_min_max(self)
        b_min, b_max = _days_min_max(other)
        if a_max < b_min:
            return True
        if a_min > b_max:
            return False
        qassert.fail(f"undecidable comparison between {self} and {other}")

    def __eq__(self, other: object) -> bool:
        """``!(p1 < p2 || p2 < p1)``, so ``60M == 5Y``; raises when undecidable."""
        if not isinstance(other, Period):
            return NotImplemented
        return not (self < other or other < self)

    def __hash__(self) -> int:
        # Equal periods must hash alike: months and years on one scale, days and weeks on another.
        if self.length == 0:
            return hash((0, TimeUnit.Days))
        if self.units == TimeUnit.Years:
            return hash((self.length * _MONTHS_PER_YEAR, TimeUnit.Months))
        if self.units == TimeUnit.Weeks:
            return hash((self.length * _DAYS_PER_WEEK, TimeUnit.Days))
        return hash((self.length, self.units))

    def __le__(self, other: Period) -> bool:
        return not other < self

    def __gt__(self, other: Period) -> bool:
        return other < self

    def __ge__(self, other: Period) -> bool:
        return not self < other

    # --- text ------------------------------------------------------------------

    def __str__(self) -> str:
        """The short format, as C++ ``operator<<``."""
        return short_period(self)


# --- formatting --------------------------------------------------------------


def short_period(p: Period) -> str:
    """``p`` in short format, e.g. ``2W`` (mirrors C++ ``io::short_period``)."""
    suffix = _SHORT_UNITS.get(p.units)
    if suffix is None:
        _unknown_unit(p.units)
    return f"{p.length}{suffix}"


def long_period(p: Period) -> str:
    """``p`` in long format, e.g. ``2 weeks`` (mirrors C++ ``io::long_period``)."""
    name = _LONG_UNITS.get(p.units)
    if name is None:
        _unknown_unit(p.units)
    return f"{p.length} {name}" if p.length == 1 else f"{p.length} {name}s"


# --- free-function extractors -----------------------------------------------


def years(p: Period) -> float:
    """Length of ``p`` expressed in years (mirrors C++ free function ``years``)."""
    if p.length == 0:
        return 0.0
    if p.units == TimeUnit.Days:
        qassert.fail("cannot convert Days into Years")
    if p.units == TimeUnit.Weeks:
        qassert.fail("cannot convert Weeks into Years")
    if p.units == TimeUnit.Months:
        return p.length / 12.0
    if p.units == TimeUnit.Years:
        return float(p.length)
    _unknown_unit(p.units)


def months(p: Period) -> float:
    if p.length == 0:
        return 0.0
    if p.units == TimeUnit.Days:
        qassert.fail("cannot convert Days into Months")
    if p.units == TimeUnit.Weeks:
        qassert.fail("cannot convert Weeks into Months")
    if p.units == TimeUnit.Months:
        return float(p.length)
    if p.units == TimeUnit.Years:
        return p.length * 12.0
    _unknown_unit(p.units)


def weeks(p: Period) -> float:
    if p.length == 0:
        return 0.0
    if p.units == TimeUnit.Days:
        return p.length / 7.0
    if p.units == TimeUnit.Weeks:
        return float(p.length)
    if p.units == TimeUnit.Months:
        qassert.fail("cannot convert Months into Weeks")
    if p.units == TimeUnit.Years:
        qassert.fail("cannot convert Years into Weeks")
    _unknown_unit(p.units)


def days(p: Period) -> float:
    if p.length == 0:
        return 0.0
    if p.units == TimeUnit.Days:
        return float(p.length)
    if p.units == TimeUnit.Weeks:
        return p.length * 7.0
    if p.units == TimeUnit.Months:
        qassert.fail("cannot convert Months into Days")
    if p.units == TimeUnit.Years:
        qassert.fail("cannot convert Years into Days")
    _unknown_unit(p.units)


def _days_min_max(p: Period) -> tuple[int, int]:
    """Fewest and most days of ``p`` (``daysMinMax``, period.cpp:262-278 in v1.44.1)."""
    n = p.length
    if p.units == TimeUnit.Days:
        return n, n
    if p.units == TimeUnit.Weeks:
        return 7 * n, 7 * n
    # For negative lengths, the longer month or year gives the minimum.
    if p.units == TimeUnit.Months:
        return (28 * n, 31 * n) if n >= 0 else (31 * n, 28 * n)
    if p.units == TimeUnit.Years:
        return (365 * n, 366 * n) if n >= 0 else (366 * n, 365 * n)
    _unknown_unit(p.units)
