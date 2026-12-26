"""Philippine calendar: Philippine Stock Exchange.

# C++ parity: ql/time/calendars/philippines.hpp + philippines.cpp (v1.44.1).

The exchange is closed on the regular holidays and on the special (non-working)
days. Those without a rule are tabulated for 2020 to 2027. Outside of these
years only the holidays with a rule are known, and years before 2011 are not
reliable.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Final

from pquantlib.time.calendar import WesternCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.weekday import Weekday

# The Islamic and Chinese festivals, the special (non-working) days proclaimed for
# one year only, election days, and the days on which the exchange itself was closed.
_TABULATED_HOLIDAYS: Final[frozenset[Date]] = frozenset(
    (
        # 2020
        Date.from_ymd(25, Month.January, 2020),  # Chinese New Year
        Date.from_ymd(25, Month.February, 2020),  # EDSA People Power Revolution Anniversary
        Date.from_ymd(17, Month.March, 2020),  # COVID-19 trading suspension
        Date.from_ymd(18, Month.March, 2020),  # Market Holiday
        Date.from_ymd(25, Month.May, 2020),  # Eid'l Fitr
        Date.from_ymd(31, Month.July, 2020),  # Eid'l Adha
        Date.from_ymd(2, Month.November, 2020),  # All Souls' Day
        Date.from_ymd(12, Month.November, 2020),  # No Trading
        Date.from_ymd(24, Month.December, 2020),  # Christmas Eve
        # 2021
        Date.from_ymd(12, Month.February, 2021),  # Chinese New Year
        Date.from_ymd(25, Month.February, 2021),  # EDSA People Power Revolution Anniversary
        Date.from_ymd(13, Month.May, 2021),  # Eid'l Fitr
        Date.from_ymd(20, Month.July, 2021),  # Eid'l Adha
        # 2022
        Date.from_ymd(1, Month.February, 2022),  # Chinese New Year
        Date.from_ymd(25, Month.February, 2022),  # EDSA People Power Revolution Anniversary
        Date.from_ymd(3, Month.May, 2022),  # Eid'l Fitr
        Date.from_ymd(9, Month.May, 2022),  # National and local elections
        Date.from_ymd(10, Month.July, 2022),  # Eid'l Adha
        Date.from_ymd(26, Month.September, 2022),  # No Trading
        Date.from_ymd(31, Month.October, 2022),  # Additional special (non-working) day
        Date.from_ymd(26, Month.December, 2022),  # Additional special (non-working) day
        # 2023
        Date.from_ymd(2, Month.January, 2023),  # Additional special (non-working) day
        Date.from_ymd(24, Month.February, 2023),  # EDSA anniversary, in lieu of February 25th
        Date.from_ymd(10, Month.April, 2023),  # Araw ng Kagitingan, in lieu of April 9th
        Date.from_ymd(21, Month.April, 2023),  # Eid'l Fitr
        Date.from_ymd(28, Month.June, 2023),  # Eid'l Adha
        Date.from_ymd(30, Month.October, 2023),  # Barangay and Sangguniang Kabataan elections
        Date.from_ymd(2, Month.November, 2023),  # All Souls' Day
        Date.from_ymd(27, Month.November, 2023),  # Bonifacio Day, in lieu of November 30th
        Date.from_ymd(26, Month.December, 2023),  # Additional special (non-working) day
        # 2024
        Date.from_ymd(9, Month.February, 2024),  # Additional special (non-working) day
        Date.from_ymd(10, Month.February, 2024),  # Chinese New Year
        Date.from_ymd(10, Month.April, 2024),  # Eid'l Fitr
        Date.from_ymd(17, Month.June, 2024),  # Eid'l Adha
        Date.from_ymd(24, Month.July, 2024),  # Closed - Typhoon
        Date.from_ymd(23, Month.August, 2024),  # Ninoy Aquino Day, in lieu of August 21st
        Date.from_ymd(2, Month.November, 2024),  # All Souls' Day
        Date.from_ymd(24, Month.December, 2024),  # Christmas Eve
        # 2025
        Date.from_ymd(29, Month.January, 2025),  # Chinese New Year
        Date.from_ymd(1, Month.April, 2025),  # Eid'l Fitr
        Date.from_ymd(12, Month.May, 2025),  # National and local elections
        Date.from_ymd(6, Month.June, 2025),  # Eid'l Adha
        Date.from_ymd(27, Month.July, 2025),  # Founding anniversary of the Iglesia ni Cristo
        Date.from_ymd(31, Month.October, 2025),  # Additional special (non-working) day
        Date.from_ymd(24, Month.December, 2025),  # Christmas Eve
        # 2026
        Date.from_ymd(17, Month.February, 2026),  # Chinese New Year
        Date.from_ymd(20, Month.March, 2026),  # Eid'l Fitr
        Date.from_ymd(27, Month.May, 2026),  # Eid'l Adha
        Date.from_ymd(2, Month.November, 2026),  # All Souls' Day
        Date.from_ymd(24, Month.December, 2026),  # Christmas Eve
        # 2027
        Date.from_ymd(6, Month.February, 2027),  # Chinese New Year
        Date.from_ymd(10, Month.March, 2027),  # Eid'l Fitr
        Date.from_ymd(17, Month.May, 2027),  # Eid'l Adha
    )
)

# Holidays with a rule that a proclamation moved to another date, or turned into
# a special working day, for one year only.
_WITHDRAWN_HOLIDAYS: Final[frozenset[Date]] = frozenset(
    (
        Date.from_ymd(31, Month.December, 2021),  # declared a special working day
        Date.from_ymd(30, Month.November, 2023),  # Bonifacio Day moved to November 27th
        Date.from_ymd(21, Month.August, 2024),  # Ninoy Aquino Day moved to August 23rd
    )
)


class Philippines(WesternCalendar):
    """Philippine calendar."""

    class Market(IntEnum):
        PSE = 0  # Philippine Stock Exchange

    def __init__(self, market: Market = Market.PSE) -> None:
        super().__init__()
        self._market = market

    def name(self) -> str:
        return "Philippine stock exchange"

    def _is_business_day(self, d: Date) -> bool:
        w = d.weekday()
        if self._is_weekend(w):
            return False
        if d in _WITHDRAWN_HOLIDAYS:
            return True
        day = d.day_of_month()
        dd = d.day_of_year()
        m = d.month()
        y = d.year()
        em = WesternCalendar.easter_monday(y)
        return not (
            # New Year's Day
            (day == 1 and m == Month.January)
            # Maundy Thursday
            or dd == em - 4
            # Good Friday
            or dd == em - 3
            # Araw ng Kagitingan (Day of Valor)
            or (day == 9 and m == Month.April)
            # Labor Day
            or (day == 1 and m == Month.May)
            # Independence Day
            or (day == 12 and m == Month.June)
            # Ninoy Aquino Day (a special non-working day since RA 9256)
            or (day == 21 and m == Month.August and y >= 2004)
            # National Heroes Day (the last Monday of August)
            or (day >= 25 and m == Month.August and w == Weekday.Monday)
            # All Saints' Day
            or (day == 1 and m == Month.November)
            # Bonifacio Day
            or (day == 30 and m == Month.November)
            # Feast of the Immaculate Conception (since RA 10966)
            or (day == 8 and m == Month.December and y >= 2018)
            # Christmas Day
            or (day == 25 and m == Month.December)
            # Rizal Day
            or (day == 30 and m == Month.December)
            # Last Day of the Year
            or (day == 31 and m == Month.December)
            or d in _TABULATED_HOLIDAYS
        )
