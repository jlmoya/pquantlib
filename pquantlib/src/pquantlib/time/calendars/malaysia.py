"""Malaysian calendar: Kuala Lumpur stock exchange (Bursa Malaysia).

# C++ parity: ql/time/calendars/malaysia.hpp + malaysia.cpp (v1.44.1).

The holidays are the federal ones gazetted for Kuala Lumpur; those of single
states are left out. The festivals without a rule are tabulated for 2015 to
2027. Outside of these years only the holidays with a fixed date are known.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Final

from pquantlib.time.calendar import WesternCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

# The lunar (Chinese and Hindu) and Islamic festivals, the substitute days granted
# when a gazetted holiday falls on a Sunday, and one-off federal closures.
_TABULATED_HOLIDAYS: Final[frozenset[Date]] = frozenset(
    (
        # 2015
        Date.from_ymd(3, Month.January, 2015),  # Maulidur Rasul
        Date.from_ymd(2, Month.February, 2015),  # Federal Territory Day
        Date.from_ymd(3, Month.February, 2015),  # Thaipusam
        Date.from_ymd(19, Month.February, 2015),  # Chinese New Year
        Date.from_ymd(20, Month.February, 2015),  # Chinese New Year
        Date.from_ymd(4, Month.May, 2015),  # Wesak Day
        Date.from_ymd(6, Month.June, 2015),  # Agong's Birthday
        Date.from_ymd(4, Month.July, 2015),  # Nuzul Al-Quran
        Date.from_ymd(17, Month.July, 2015),  # Hari Raya Aidilfitri
        Date.from_ymd(18, Month.July, 2015),  # Hari Raya Aidilfitri
        Date.from_ymd(24, Month.September, 2015),  # Hari Raya Haji
        Date.from_ymd(14, Month.October, 2015),  # Awal Muharram
        Date.from_ymd(10, Month.November, 2015),  # Deepavali
        Date.from_ymd(24, Month.December, 2015),  # Maulidur Rasul
        # 2016
        Date.from_ymd(24, Month.January, 2016),  # Thaipusam
        Date.from_ymd(25, Month.January, 2016),  # Thaipusam
        Date.from_ymd(8, Month.February, 2016),  # Chinese New Year
        Date.from_ymd(9, Month.February, 2016),  # Chinese New Year
        Date.from_ymd(2, Month.May, 2016),  # Labour Day
        Date.from_ymd(21, Month.May, 2016),  # Wesak Day
        Date.from_ymd(4, Month.June, 2016),  # Agong's Birthday
        Date.from_ymd(22, Month.June, 2016),  # Nuzul Al-Quran
        Date.from_ymd(6, Month.July, 2016),  # Hari Raya Aidilfitri
        Date.from_ymd(7, Month.July, 2016),  # Hari Raya Aidilfitri
        Date.from_ymd(12, Month.September, 2016),  # Hari Raya Haji
        Date.from_ymd(2, Month.October, 2016),  # Awal Muharram
        Date.from_ymd(3, Month.October, 2016),  # Awal Muharram
        Date.from_ymd(29, Month.October, 2016),  # Deepavali
        Date.from_ymd(12, Month.December, 2016),  # Maulidur Rasul
        Date.from_ymd(26, Month.December, 2016),  # Christmas Day (in lieu)
        # 2017
        Date.from_ymd(2, Month.January, 2017),  # New Year's Day (in lieu)
        Date.from_ymd(28, Month.January, 2017),  # Chinese New Year
        Date.from_ymd(29, Month.January, 2017),  # Chinese New Year
        Date.from_ymd(30, Month.January, 2017),  # Chinese New Year
        Date.from_ymd(9, Month.February, 2017),  # Thaipusam
        Date.from_ymd(11, Month.February, 2017),  # Thaipusam
        Date.from_ymd(24, Month.April, 2017),  # Installation of the 15th Yang di-Pertuan Agong
        Date.from_ymd(10, Month.May, 2017),  # Wesak Day
        Date.from_ymd(3, Month.June, 2017),  # Agong's Birthday
        Date.from_ymd(11, Month.June, 2017),  # Nuzul Al-Quran
        Date.from_ymd(12, Month.June, 2017),  # Nuzul Al-Quran
        Date.from_ymd(25, Month.June, 2017),  # Hari Raya Aidilfitri
        Date.from_ymd(26, Month.June, 2017),  # Hari Raya Aidilfitri
        Date.from_ymd(27, Month.June, 2017),  # Hari Raya Aidilfitri
        Date.from_ymd(1, Month.September, 2017),  # Hari Raya Haji
        Date.from_ymd(4, Month.September, 2017),  # Special holiday, 29th SEA Games
        Date.from_ymd(22, Month.September, 2017),  # Awal Muharram
        Date.from_ymd(18, Month.October, 2017),  # Deepavali
        Date.from_ymd(1, Month.December, 2017),  # Maulidur Rasul
        # 2018
        Date.from_ymd(31, Month.January, 2018),  # Thaipusam
        Date.from_ymd(16, Month.February, 2018),  # Chinese New Year
        Date.from_ymd(17, Month.February, 2018),  # Chinese New Year
        Date.from_ymd(9, Month.May, 2018),  # GE14 polling day
        Date.from_ymd(10, Month.May, 2018),  # Special Holiday
        Date.from_ymd(11, Month.May, 2018),  # Special Holiday
        Date.from_ymd(29, Month.May, 2018),  # Wesak Day
        Date.from_ymd(2, Month.June, 2018),  # Nuzul Al-Quran
        Date.from_ymd(15, Month.June, 2018),  # Hari Raya Aidilfitri
        Date.from_ymd(16, Month.June, 2018),  # Hari Raya Aidilfitri
        Date.from_ymd(22, Month.August, 2018),  # Hari Raya Haji
        Date.from_ymd(10, Month.September, 2018),  # Agong's Birthday
        Date.from_ymd(11, Month.September, 2018),  # Awal Muharram
        Date.from_ymd(17, Month.September, 2018),  # Malaysia Day (in lieu)
        Date.from_ymd(6, Month.November, 2018),  # Deepavali
        Date.from_ymd(20, Month.November, 2018),  # Maulidur Rasul
        # 2019
        Date.from_ymd(21, Month.January, 2019),  # Thaipusam
        Date.from_ymd(5, Month.February, 2019),  # Chinese New Year
        Date.from_ymd(6, Month.February, 2019),  # Chinese New Year
        Date.from_ymd(20, Month.May, 2019),  # Wesak Day
        Date.from_ymd(22, Month.May, 2019),  # Nuzul Al-Quran
        Date.from_ymd(5, Month.June, 2019),  # Hari Raya Aidilfitri
        Date.from_ymd(6, Month.June, 2019),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(30, Month.July, 2019),  # Installation of the 16th Yang di-Pertuan Agong
        Date.from_ymd(11, Month.August, 2019),  # Hari Raya Haji
        Date.from_ymd(12, Month.August, 2019),  # Hari Raya Haji (in lieu)
        Date.from_ymd(1, Month.September, 2019),  # Awal Muharram
        Date.from_ymd(2, Month.September, 2019),  # Awal Muharram (in lieu)
        Date.from_ymd(9, Month.September, 2019),  # Agong's Birthday
        Date.from_ymd(27, Month.October, 2019),  # Deepavali
        Date.from_ymd(28, Month.October, 2019),  # Deepavali (in lieu)
        Date.from_ymd(9, Month.November, 2019),  # Maulidur Rasul
        # 2020
        Date.from_ymd(25, Month.January, 2020),  # Chinese New Year
        Date.from_ymd(26, Month.January, 2020),  # Chinese New Year
        Date.from_ymd(27, Month.January, 2020),  # Chinese New Year
        Date.from_ymd(9, Month.February, 2020),  # Thaipusam
        Date.from_ymd(7, Month.May, 2020),  # Wesak Day
        Date.from_ymd(10, Month.May, 2020),  # Nuzul Al-Quran
        Date.from_ymd(11, Month.May, 2020),  # Nuzul Al-Quran (in lieu)
        Date.from_ymd(24, Month.May, 2020),  # Hari Raya Aidilfitri
        Date.from_ymd(25, Month.May, 2020),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(26, Month.May, 2020),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(8, Month.June, 2020),  # Agong's Birthday
        Date.from_ymd(31, Month.July, 2020),  # Hari Raya Haji
        Date.from_ymd(20, Month.August, 2020),  # Awal Muharram
        Date.from_ymd(29, Month.October, 2020),  # Maulidur Rasul
        Date.from_ymd(14, Month.November, 2020),  # Deepavali
        # 2021
        Date.from_ymd(28, Month.January, 2021),  # Thaipusam
        Date.from_ymd(12, Month.February, 2021),  # Chinese New Year
        Date.from_ymd(13, Month.February, 2021),  # Chinese New Year
        Date.from_ymd(29, Month.April, 2021),  # Nuzul Al-Quran
        Date.from_ymd(13, Month.May, 2021),  # Hari Raya Aidilfitri
        Date.from_ymd(14, Month.May, 2021),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(26, Month.May, 2021),  # Wesak Day
        Date.from_ymd(7, Month.June, 2021),  # Agong's Birthday
        Date.from_ymd(20, Month.July, 2021),  # Hari Raya Haji
        Date.from_ymd(10, Month.August, 2021),  # Awal Muharram
        Date.from_ymd(19, Month.October, 2021),  # Maulidur Rasul
        Date.from_ymd(4, Month.November, 2021),  # Deepavali
        Date.from_ymd(3, Month.December, 2021),  # Special Holiday (Federal Territories)
        # 2022
        Date.from_ymd(18, Month.January, 2022),  # Thaipusam
        Date.from_ymd(1, Month.February, 2022),  # Chinese New Year
        Date.from_ymd(2, Month.February, 2022),  # Chinese New Year
        Date.from_ymd(3, Month.February, 2022),  # Federal Territory Day (in lieu)
        Date.from_ymd(19, Month.April, 2022),  # Nuzul Al-Quran
        Date.from_ymd(2, Month.May, 2022),  # Hari Raya Aidilfitri
        Date.from_ymd(3, Month.May, 2022),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(4, Month.May, 2022),  # Labour Day (in lieu)
        Date.from_ymd(15, Month.May, 2022),  # Wesak Day
        Date.from_ymd(16, Month.May, 2022),  # Wesak Day (in lieu)
        Date.from_ymd(6, Month.June, 2022),  # Agong's Birthday
        Date.from_ymd(10, Month.July, 2022),  # Hari Raya Haji
        Date.from_ymd(11, Month.July, 2022),  # Hari Raya Haji (in lieu)
        Date.from_ymd(30, Month.July, 2022),  # Awal Muharram
        Date.from_ymd(9, Month.October, 2022),  # Maulidur Rasul
        Date.from_ymd(10, Month.October, 2022),  # Maulidur Rasul (in lieu)
        Date.from_ymd(24, Month.October, 2022),  # Deepavali
        Date.from_ymd(18, Month.November, 2022),  # Special days
        Date.from_ymd(28, Month.November, 2022),  # Special Bank Holiday
        Date.from_ymd(26, Month.December, 2022),  # Christmas Day (in lieu)
        # 2023
        Date.from_ymd(2, Month.January, 2023),  # New Year's Day (in lieu)
        Date.from_ymd(22, Month.January, 2023),  # Chinese New Year
        Date.from_ymd(23, Month.January, 2023),  # Chinese New Year
        Date.from_ymd(24, Month.January, 2023),  # Chinese New Year
        Date.from_ymd(5, Month.February, 2023),  # Thaipusam
        Date.from_ymd(6, Month.February, 2023),  # Thaipusam (in lieu)
        Date.from_ymd(8, Month.April, 2023),  # Nuzul Al-Quran
        Date.from_ymd(21, Month.April, 2023),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(22, Month.April, 2023),  # Hari Raya Aidilfitri
        Date.from_ymd(23, Month.April, 2023),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(24, Month.April, 2023),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(4, Month.May, 2023),  # Wesak Day
        Date.from_ymd(5, Month.June, 2023),  # Agong's Birthday
        Date.from_ymd(29, Month.June, 2023),  # Hari Raya Haji
        Date.from_ymd(19, Month.July, 2023),  # Awal Muharram
        Date.from_ymd(28, Month.September, 2023),  # Maulidur Rasul
        Date.from_ymd(12, Month.November, 2023),  # Deepavali
        Date.from_ymd(13, Month.November, 2023),  # Deepavali (in lieu)
        # 2024
        Date.from_ymd(25, Month.January, 2024),  # Thaipusam
        Date.from_ymd(10, Month.February, 2024),  # Chinese New Year
        Date.from_ymd(11, Month.February, 2024),  # Chinese New Year
        Date.from_ymd(12, Month.February, 2024),  # Chinese New Year
        Date.from_ymd(28, Month.March, 2024),  # Nuzul Al-Quran
        Date.from_ymd(10, Month.April, 2024),  # Hari Raya Aidilfitri
        Date.from_ymd(11, Month.April, 2024),  # Hari Raya Aidilfitri
        Date.from_ymd(22, Month.May, 2024),  # Wesak Day
        Date.from_ymd(3, Month.June, 2024),  # Agong's Birthday
        Date.from_ymd(17, Month.June, 2024),  # Hari Raya Haji
        Date.from_ymd(7, Month.July, 2024),  # Awal Muharram
        Date.from_ymd(8, Month.July, 2024),  # Awal Muharram
        Date.from_ymd(16, Month.September, 2024),  # Maulidur Rasul
        Date.from_ymd(31, Month.October, 2024),  # Deepavali
        # 2025
        Date.from_ymd(29, Month.January, 2025),  # Chinese New Year
        Date.from_ymd(30, Month.January, 2025),  # Chinese New Year
        Date.from_ymd(11, Month.February, 2025),  # Thaipusam
        Date.from_ymd(18, Month.March, 2025),  # Nuzul Al-Quran
        Date.from_ymd(30, Month.March, 2025),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(31, Month.March, 2025),  # Hari Raya Aidilfitri
        Date.from_ymd(1, Month.April, 2025),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(12, Month.May, 2025),  # Wesak Day
        Date.from_ymd(2, Month.June, 2025),  # Agong's Birthday
        Date.from_ymd(7, Month.June, 2025),  # Hari Raya Haji
        Date.from_ymd(27, Month.June, 2025),  # Awal Muharram
        Date.from_ymd(1, Month.September, 2025),  # National Day (in lieu)
        Date.from_ymd(5, Month.September, 2025),  # Maulidur Rasul
        Date.from_ymd(15, Month.September, 2025),  # Malaysia Day (in lieu)
        Date.from_ymd(20, Month.October, 2025),  # Deepavali
        # 2026
        Date.from_ymd(1, Month.February, 2026),  # Thaipusam
        Date.from_ymd(2, Month.February, 2026),  # Thaipusam (in lieu)
        Date.from_ymd(17, Month.February, 2026),  # Chinese New Year
        Date.from_ymd(18, Month.February, 2026),  # Chinese New Year
        Date.from_ymd(7, Month.March, 2026),  # Nuzul Al-Quran
        Date.from_ymd(20, Month.March, 2026),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(21, Month.March, 2026),  # Hari Raya Aidilfitri
        Date.from_ymd(22, Month.March, 2026),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(23, Month.March, 2026),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(27, Month.May, 2026),  # Hari Raya Haji
        Date.from_ymd(31, Month.May, 2026),  # Wesak Day
        Date.from_ymd(1, Month.June, 2026),  # Agong's Birthday
        Date.from_ymd(17, Month.June, 2026),  # Awal Muharram
        Date.from_ymd(25, Month.August, 2026),  # Maulidur Rasul
        Date.from_ymd(8, Month.November, 2026),  # Deepavali
        Date.from_ymd(9, Month.November, 2026),  # Deepavali (in lieu)
        # 2027
        Date.from_ymd(22, Month.January, 2027),  # Thaipusam
        Date.from_ymd(6, Month.February, 2027),  # Chinese New Year
        Date.from_ymd(7, Month.February, 2027),  # Chinese New Year
        Date.from_ymd(24, Month.February, 2027),  # Nuzul Al-Quran
        Date.from_ymd(10, Month.March, 2027),  # Hari Raya Aidilfitri
        Date.from_ymd(11, Month.March, 2027),  # Hari Raya Aidilfitri (in lieu)
        Date.from_ymd(17, Month.May, 2027),  # Hari Raya Haji (in lieu)
        Date.from_ymd(20, Month.May, 2027),  # Wesak Day
        Date.from_ymd(5, Month.June, 2027),  # Agong's Birthday
        Date.from_ymd(6, Month.June, 2027),  # Awal Muharram
        Date.from_ymd(15, Month.August, 2027),  # Maulidur Rasul
        Date.from_ymd(30, Month.October, 2027),  # Deepavali
    )
)


class Malaysia(WesternCalendar):
    """Malaysian calendar."""

    class Market(IntEnum):
        KLSE = 0  # Kuala Lumpur stock exchange (Bursa Malaysia)

    def __init__(self, market: Market = Market.KLSE) -> None:
        super().__init__()
        self._market = market

    def name(self) -> str:
        return "Kuala Lumpur stock exchange"

    def _is_business_day(self, d: Date) -> bool:
        day = d.day_of_month()
        m = d.month()
        return not (
            self._is_weekend(d.weekday())
            # New Year's Day
            or (day == 1 and m == Month.January)
            # Federal Territory Day
            or (day == 1 and m == Month.February)
            # Labour Day
            or (day == 1 and m == Month.May)
            # National Day
            or (day == 31 and m == Month.August)
            # Malaysia Day (a federal holiday since 2010)
            or (day == 16 and m == Month.September and d.year() >= 2010)
            # Christmas Day
            or (day == 25 and m == Month.December)
            or d in _TABULATED_HOLIDAYS
        )
