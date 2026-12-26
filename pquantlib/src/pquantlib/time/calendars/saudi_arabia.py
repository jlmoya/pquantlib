"""Saudi Arabia (Tadawul) calendar.

# C++ parity: ql/time/calendars/saudiarabia.hpp + .cpp (v1.44.1).

Saudi Arabia uses a Friday+Saturday weekend (NOT Sat+Sun), so the
calendar inherits ``Calendar`` directly rather than ``WesternCalendar``
and provides its own ``_is_weekend``. The ``_is_business_day`` rule
additionally consults a date-dependent "true weekend" check because the
Saudi weekend changed from (Thursday, Friday) to (Friday, Saturday) on
29-June-2013 — see C++ anonymous-namespace ``isTrueWeekend``.

The Eid Al-Adha and Eid Al-Fitr holidays are tables taken straight from the
C++ source.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Final

from pquantlib import qassert
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.weekday import Weekday


class SaudiArabiaMarket(IntEnum):
    Tadawul = 0  # Tadawul financial market


# First and last days of the Eid holidays of the exchange. Those of 2012 to 2015 were
# documented by the exchange, and those from 2023 on follow its holiday calendar. The
# others go from the day before Eid to the fourth day after it.
# C++ parity: ``isEidAlAdha`` and ``isEidAlFitr``, saudiarabia.cpp:54-130 (v1.44.1).
_EID_AL_ADHA: Final[tuple[tuple[Date, Date], ...]] = (
    (Date.from_ymd(6, Month.April, 1998), Date.from_ymd(11, Month.April, 1998)),
    (Date.from_ymd(26, Month.March, 1999), Date.from_ymd(31, Month.March, 1999)),
    (Date.from_ymd(15, Month.March, 2000), Date.from_ymd(20, Month.March, 2000)),
    (Date.from_ymd(4, Month.March, 2001), Date.from_ymd(9, Month.March, 2001)),
    (Date.from_ymd(22, Month.February, 2002), Date.from_ymd(27, Month.February, 2002)),
    (Date.from_ymd(11, Month.February, 2003), Date.from_ymd(16, Month.February, 2003)),
    (Date.from_ymd(31, Month.January, 2004), Date.from_ymd(5, Month.February, 2004)),
    (Date.from_ymd(20, Month.January, 2005), Date.from_ymd(25, Month.January, 2005)),
    (Date.from_ymd(9, Month.January, 2006), Date.from_ymd(14, Month.January, 2006)),
    (Date.from_ymd(30, Month.December, 2006), Date.from_ymd(4, Month.January, 2007)),
    (Date.from_ymd(19, Month.December, 2007), Date.from_ymd(24, Month.December, 2007)),
    (Date.from_ymd(7, Month.December, 2008), Date.from_ymd(12, Month.December, 2008)),
    (Date.from_ymd(26, Month.November, 2009), Date.from_ymd(1, Month.December, 2009)),
    (Date.from_ymd(15, Month.November, 2010), Date.from_ymd(20, Month.November, 2010)),
    (Date.from_ymd(5, Month.November, 2011), Date.from_ymd(10, Month.November, 2011)),
    (Date.from_ymd(25, Month.October, 2012), Date.from_ymd(3, Month.November, 2012)),
    (Date.from_ymd(11, Month.October, 2013), Date.from_ymd(19, Month.October, 2013)),
    (Date.from_ymd(3, Month.October, 2014), Date.from_ymd(11, Month.October, 2014)),
    (Date.from_ymd(22, Month.September, 2015), Date.from_ymd(27, Month.September, 2015)),
    (Date.from_ymd(10, Month.September, 2016), Date.from_ymd(15, Month.September, 2016)),
    (Date.from_ymd(31, Month.August, 2017), Date.from_ymd(5, Month.September, 2017)),
    (Date.from_ymd(22, Month.August, 2018), Date.from_ymd(27, Month.August, 2018)),
    (Date.from_ymd(11, Month.August, 2019), Date.from_ymd(16, Month.August, 2019)),
    (Date.from_ymd(30, Month.July, 2020), Date.from_ymd(4, Month.August, 2020)),
    (Date.from_ymd(19, Month.July, 2021), Date.from_ymd(24, Month.July, 2021)),
    (Date.from_ymd(9, Month.July, 2022), Date.from_ymd(14, Month.July, 2022)),
    (Date.from_ymd(23, Month.June, 2023), Date.from_ymd(1, Month.July, 2023)),
    (Date.from_ymd(14, Month.June, 2024), Date.from_ymd(22, Month.June, 2024)),
    (Date.from_ymd(5, Month.June, 2025), Date.from_ymd(10, Month.June, 2025)),
    (Date.from_ymd(22, Month.May, 2026), Date.from_ymd(30, Month.May, 2026)),
    (Date.from_ymd(16, Month.May, 2027), Date.from_ymd(20, Month.May, 2027)),
    (Date.from_ymd(3, Month.May, 2028), Date.from_ymd(9, Month.May, 2028)),
    (Date.from_ymd(22, Month.April, 2029), Date.from_ymd(26, Month.April, 2029)),
)

_EID_AL_FITR: Final[tuple[tuple[Date, Date], ...]] = (
    (Date.from_ymd(15, Month.December, 2001), Date.from_ymd(20, Month.December, 2001)),
    (Date.from_ymd(4, Month.December, 2002), Date.from_ymd(9, Month.December, 2002)),
    (Date.from_ymd(24, Month.November, 2003), Date.from_ymd(29, Month.November, 2003)),
    (Date.from_ymd(12, Month.November, 2004), Date.from_ymd(17, Month.November, 2004)),
    (Date.from_ymd(2, Month.November, 2005), Date.from_ymd(7, Month.November, 2005)),
    (Date.from_ymd(22, Month.October, 2006), Date.from_ymd(27, Month.October, 2006)),
    (Date.from_ymd(11, Month.October, 2007), Date.from_ymd(16, Month.October, 2007)),
    (Date.from_ymd(29, Month.September, 2008), Date.from_ymd(4, Month.October, 2008)),
    (Date.from_ymd(19, Month.September, 2009), Date.from_ymd(24, Month.September, 2009)),
    (Date.from_ymd(9, Month.September, 2010), Date.from_ymd(14, Month.September, 2010)),
    (Date.from_ymd(29, Month.August, 2011), Date.from_ymd(3, Month.September, 2011)),
    (Date.from_ymd(16, Month.August, 2012), Date.from_ymd(24, Month.August, 2012)),
    (Date.from_ymd(6, Month.August, 2013), Date.from_ymd(12, Month.August, 2013)),
    (Date.from_ymd(25, Month.July, 2014), Date.from_ymd(3, Month.August, 2014)),
    (Date.from_ymd(18, Month.July, 2015), Date.from_ymd(21, Month.July, 2015)),
    (Date.from_ymd(5, Month.July, 2016), Date.from_ymd(10, Month.July, 2016)),
    (Date.from_ymd(24, Month.June, 2017), Date.from_ymd(29, Month.June, 2017)),
    (Date.from_ymd(14, Month.June, 2018), Date.from_ymd(19, Month.June, 2018)),
    (Date.from_ymd(3, Month.June, 2019), Date.from_ymd(8, Month.June, 2019)),
    (Date.from_ymd(23, Month.May, 2020), Date.from_ymd(28, Month.May, 2020)),
    (Date.from_ymd(12, Month.May, 2021), Date.from_ymd(17, Month.May, 2021)),
    (Date.from_ymd(1, Month.May, 2022), Date.from_ymd(6, Month.May, 2022)),
    (Date.from_ymd(17, Month.April, 2023), Date.from_ymd(25, Month.April, 2023)),
    (Date.from_ymd(4, Month.April, 2024), Date.from_ymd(14, Month.April, 2024)),
    (Date.from_ymd(27, Month.March, 2025), Date.from_ymd(2, Month.April, 2025)),
    (Date.from_ymd(17, Month.March, 2026), Date.from_ymd(23, Month.March, 2026)),
    (Date.from_ymd(7, Month.March, 2027), Date.from_ymd(11, Month.March, 2027)),
    (Date.from_ymd(27, Month.February, 2028), Date.from_ymd(2, Month.March, 2028)),
    (Date.from_ymd(12, Month.February, 2029), Date.from_ymd(18, Month.February, 2029)),
)

# Saudi weekend changed from (Thursday, Friday) to (Friday, Saturday) on 29-June-2013.
_WEEKEND_CHANGE_DATE: Final[Date] = Date.from_ymd(29, Month.June, 2013)


def _is_true_weekend(d: Date) -> bool:
    w = d.weekday()
    if d < _WEEKEND_CHANGE_DATE:
        return w in (Weekday.Thursday, Weekday.Friday)
    return w in (Weekday.Friday, Weekday.Saturday)


def _is_in_window(d: Date, windows: tuple[tuple[Date, Date], ...]) -> bool:
    return any(first <= d <= last for first, last in windows)


class SaudiArabia(Calendar):
    """Saudi Arabian Tadawul calendar."""

    def __init__(self, market: SaudiArabiaMarket = SaudiArabiaMarket.Tadawul) -> None:
        super().__init__()
        # C++ ``QL_FAIL("unknown market")`` for any other value.
        qassert.require(market == SaudiArabiaMarket.Tadawul, "unknown market")
        self._market: SaudiArabiaMarket = market

    def name(self) -> str:
        return "Tadawul"

    def _is_weekend(self, w: Weekday) -> bool:
        # C++ ``TadawulImpl::isWeekend`` (static rule — Friday + Saturday).
        return w in (Weekday.Friday, Weekday.Saturday)

    def _is_business_day(self, d: Date) -> bool:
        day = d.day_of_month()
        m = d.month()
        y = d.year()
        return not (
            _is_true_weekend(d)
            or _is_in_window(d, _EID_AL_ADHA)
            or _is_in_window(d, _EID_AL_FITR)
            # National Day
            or (day == 23 and m == Month.September)
            # Founding Day (from 2022; the following Sunday when it is on a Friday or Saturday)
            or (
                (day == 22 or (day in (23, 24) and d.weekday() == Weekday.Sunday))
                and m == Month.February
                and y >= 2022
            )
            # other one-shot holidays
            or (day == 26 and m == Month.February and y == 2011)
            or (day == 19 and m == Month.March and y == 2011)
        )
