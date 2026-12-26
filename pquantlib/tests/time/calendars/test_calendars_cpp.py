"""The days that the C++ test suite expects of the calendars.

# C++ parity: ql/test-suite/calendars.cpp (v1.44.1), with the same names. The
modified, joint and bespoke calendars are in ``test_calendar.py``.

The days are written ``day/month``, by year.
"""

from __future__ import annotations

import itertools

import pytest

from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.argentina import Argentina
from pquantlib.time.calendars.australia import Australia
from pquantlib.time.calendars.austria import Austria, AustriaMarket
from pquantlib.time.calendars.botswana import Botswana
from pquantlib.time.calendars.brazil import Brazil
from pquantlib.time.calendars.canada import Canada
from pquantlib.time.calendars.chile import Chile
from pquantlib.time.calendars.china import China
from pquantlib.time.calendars.croatia import Croatia
from pquantlib.time.calendars.czech_republic import CzechRepublic
from pquantlib.time.calendars.czech_republic import Market as CzechRepublicMarket
from pquantlib.time.calendars.denmark import Denmark
from pquantlib.time.calendars.finland import Finland
from pquantlib.time.calendars.france import France, FranceMarket
from pquantlib.time.calendars.germany import Germany, GermanyMarket
from pquantlib.time.calendars.hong_kong import HongKong
from pquantlib.time.calendars.hungary import Hungary
from pquantlib.time.calendars.iceland import Iceland
from pquantlib.time.calendars.iceland import Market as IcelandMarket
from pquantlib.time.calendars.india import India
from pquantlib.time.calendars.indonesia import Indonesia
from pquantlib.time.calendars.israel import Israel, IsraelMarket
from pquantlib.time.calendars.italy import Italy, ItalyMarket
from pquantlib.time.calendars.malaysia import Malaysia
from pquantlib.time.calendars.malta import Malta
from pquantlib.time.calendars.mexico import Mexico
from pquantlib.time.calendars.montenegro import Montenegro
from pquantlib.time.calendars.new_zealand import NewZealand
from pquantlib.time.calendars.north_macedonia import NorthMacedonia
from pquantlib.time.calendars.norway import Norway
from pquantlib.time.calendars.philippines import Philippines
from pquantlib.time.calendars.poland import Poland, PolandMarket
from pquantlib.time.calendars.romania import Romania, RomaniaMarket
from pquantlib.time.calendars.russia import Russia, RussiaMarket
from pquantlib.time.calendars.saudi_arabia import SaudiArabia
from pquantlib.time.calendars.serbia import Serbia
from pquantlib.time.calendars.singapore import Singapore
from pquantlib.time.calendars.slovakia import Slovakia, SlovakiaMarket
from pquantlib.time.calendars.slovenia import Slovenia
from pquantlib.time.calendars.south_africa import SouthAfrica
from pquantlib.time.calendars.south_korea import SouthKorea
from pquantlib.time.calendars.sweden import Sweden
from pquantlib.time.calendars.switzerland import Switzerland
from pquantlib.time.calendars.taiwan import Taiwan, TaiwanMarket
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.thailand import Thailand
from pquantlib.time.calendars.turkey import Turkey
from pquantlib.time.calendars.ukraine import Market as UkraineMarket
from pquantlib.time.calendars.ukraine import Ukraine
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.calendars.uzbekistan import Uzbekistan
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.weekday import Weekday


def _d(day: int, month: int, year: int) -> Date:
    return Date.from_ymd(day, Month(month), year)


def _dates(days: dict[int, str]) -> list[Date]:
    return [
        _d(int(day), int(month), year)
        for year, text in days.items()
        for day, month in (item.split("/") for item in text.split())
    ]


def _check_holiday_list(
    calendar: Calendar, first: Date, last: Date, expected: dict[int, str], include_weekends: bool = False
) -> None:
    calculated = set(calendar.holiday_list(first, last, include_weekends))
    dates = set(_dates(expected))
    assert not calculated - dates, "calculated but not expected"
    assert not dates - calculated, "expected but not calculated"


def _check_holidays(calendar: Calendar, days: dict[int, str]) -> None:
    assert [d for d in _dates(days) if not calendar.is_holiday(d)] == []


def _check_business_days(calendar: Calendar, days: dict[int, str]) -> None:
    assert [d for d in _dates(days) if not calendar.is_business_day(d)] == []


def test_us_settlement() -> None:
    c = UnitedStates(UnitedStates.Market.Settlement)
    assert c.name() == "US settlement"
    _check_holiday_list(
        c,
        _d(1, 1, 2004),
        _d(31, 12, 2005),
        {
            2004: "1/1 19/1 16/2 31/5 5/7 6/9 11/10 11/11 25/11 24/12 31/12",
            2005: "17/1 21/2 30/5 4/7 5/9 10/10 11/11 24/11 26/12",
        },
    )
    _check_holiday_list(
        c, _d(1, 1, 1961), _d(31, 12, 1961), {1961: "2/1 22/2 30/5 4/7 4/9 10/11 23/11 25/12"}
    )


def test_us_government_bond_market() -> None:
    c = UnitedStates(UnitedStates.Market.GovernmentBond)
    assert c.name() == "US government bond market"
    _check_holiday_list(
        c,
        _d(1, 1, 2004),
        _d(31, 12, 2004),
        {2004: "1/1 19/1 16/2 9/4 31/5 11/6 5/7 6/9 11/10 11/11 25/11 24/12"},
    )


def test_us_new_york_stock_exchange() -> None:
    c = UnitedStates(UnitedStates.Market.NYSE)
    assert c.name() == "New York stock exchange"
    _check_holiday_list(
        c,
        _d(1, 1, 2004),
        _d(31, 12, 2006),
        {
            2004: "1/1 19/1 16/2 9/4 31/5 11/6 5/7 6/9 25/11 24/12",
            2005: "17/1 21/2 25/3 30/5 4/7 5/9 24/11 26/12",
            2006: "2/1 16/1 20/2 14/4 29/5 4/7 4/9 23/11 25/12",
        },
    )
    _check_holidays(
        c,
        {
            2012: "30/10 29/10",
            2004: "11/6",
            2001: "14/9 13/9 12/9 11/9",
            1994: "27/4",
            1985: "27/9",
            1977: "14/7",
            1973: "25/1",
            1972: "28/12 7/11",
            1969: "21/7 31/3 10/2",
            1968: "5/7 9/4 12/6 19/6 26/6 3/7 10/7 17/7 20/11 27/11 4/12 11/12 18/12 5/11",
            1965: "24/12",
            1963: "25/11",
            1961: "29/5",
            1958: "26/12",
            1956: "24/12",
            1954: "24/12",
            1980: "4/11",
            1976: "2/11",
            1964: "3/11",
        },
    )


def test_sofr() -> None:
    assert UnitedStates(UnitedStates.Market.SOFR).name() == "SOFR fixing calendar"
    _check_holidays(
        UnitedStates(UnitedStates.Market.SOFR),
        {
            2017: "14/4",
            2018: "30/3",
            2019: "19/4",
            2020: "10/4",
            2021: "2/4",
            2022: "15/4",
            2023: "7/4",
            2024: "29/3",
            2025: "18/4",
            2026: "3/4",
            2027: "26/3",
            2028: "14/4",
            2029: "30/3",
            2030: "19/4",
            2031: "11/4",
        },
    )


def test_us_federal_reserve_juneteenth() -> None:
    fed_calendar = UnitedStates(UnitedStates.Market.FederalReserve)
    assert fed_calendar.name() == "Federal Reserve Bankwire System"
    _check_holidays(
        fed_calendar,
        {
            2022: "20/6",
            2023: "19/6",
            2024: "19/6",
            2025: "19/6",
            2027: "19/6",
            2028: "19/6",
            2029: "19/6",
            2030: "19/6",
            2031: "19/6",
            2033: "20/6",
        },
    )
    _check_business_days(fed_calendar, {2027: "18/6"})


def test_us_libor_impact_calendar() -> None:
    settlement = UnitedStates(UnitedStates.Market.Settlement)
    libor_impact = UnitedStates(UnitedStates.Market.LiborImpact)
    assert libor_impact.name() == "US with Libor impact"
    _check_holidays(settlement, {2020: "3/7"})
    _check_business_days(libor_impact, {2020: "3/7"})


def test_us_nerc_calendar() -> None:
    settlement = UnitedStates(UnitedStates.Market.Settlement)
    nerc = UnitedStates(UnitedStates.Market.NERC)
    assert nerc.name() == "North American Energy Reliability Council"
    _check_holidays(settlement, {2024: "19/6"})
    _check_business_days(nerc, {2024: "19/6"})


def test_target() -> None:
    c = TARGET()
    _check_holiday_list(
        c,
        _d(1, 1, 1999),
        _d(31, 12, 2006),
        {
            1999: "1/1 31/12",
            2000: "21/4 24/4 1/5 25/12 26/12",
            2001: "1/1 13/4 16/4 1/5 25/12 26/12 31/12",
            2002: "1/1 29/3 1/4 1/5 25/12 26/12",
            2003: "1/1 18/4 21/4 1/5 25/12 26/12",
            2004: "1/1 9/4 12/4",
            2005: "25/3 28/3 26/12",
            2006: "14/4 17/4 1/5 25/12 26/12",
        },
    )


def test_germany_frankfurt() -> None:
    c = Germany(GermanyMarket.FrankfurtStockExchange)
    assert c.name() == "Frankfurt stock exchange"
    _check_holiday_list(
        c,
        _d(1, 1, 2003),
        _d(31, 12, 2004),
        {
            2003: "1/1 18/4 21/4 1/5 24/12 25/12 26/12",
            2004: "1/1 9/4 12/4 24/12",
        },
    )


def test_germany_eurex() -> None:
    c = Germany(GermanyMarket.Eurex)
    assert c.name() == "Eurex"
    _check_holiday_list(
        c,
        _d(1, 1, 2003),
        _d(31, 12, 2004),
        {
            2003: "1/1 18/4 21/4 1/5 24/12 25/12 26/12 31/12",
            2004: "1/1 9/4 12/4 24/12 31/12",
        },
    )


def test_germany_xetra() -> None:
    c = Germany(GermanyMarket.Xetra)
    assert c.name() == "Xetra"
    _check_holiday_list(
        c,
        _d(1, 1, 2003),
        _d(31, 12, 2004),
        {
            2003: "1/1 18/4 21/4 1/5 24/12 25/12 26/12",
            2004: "1/1 9/4 12/4 24/12",
        },
    )


def test_germany_settlement_calendar() -> None:
    settlement = Germany(GermanyMarket.Settlement)
    frankfurt = Germany(GermanyMarket.FrankfurtStockExchange)
    assert settlement.name() == "German settlement"
    _check_holidays(settlement, {2024: "30/5"})
    _check_business_days(frankfurt, {2024: "30/5"})


def test_germany_euwax_calendar() -> None:
    euwax = Germany(GermanyMarket.Euwax)
    xetra = Germany(GermanyMarket.Xetra)
    assert euwax.name() == "Euwax"
    _check_holidays(euwax, {2024: "20/5"})
    _check_business_days(xetra, {2024: "20/5"})


def test_uk_settlement() -> None:
    c = UnitedKingdom(UnitedKingdom.Market.Settlement)
    _check_holiday_list(
        c,
        _d(1, 1, 2004),
        _d(31, 12, 2007),
        {
            2004: "1/1 9/4 12/4 3/5 31/5 30/8 27/12 28/12",
            2005: "3/1 25/3 28/3 2/5 30/5 29/8 26/12 27/12",
            2006: "2/1 14/4 17/4 1/5 29/5 28/8 25/12 26/12",
            2007: "1/1 6/4 9/4 7/5 28/5 27/8 25/12 26/12",
        },
    )


def test_uk_exchange() -> None:
    c = UnitedKingdom(UnitedKingdom.Market.Exchange)
    _check_holiday_list(
        c,
        _d(1, 1, 2004),
        _d(31, 12, 2007),
        {
            2004: "1/1 9/4 12/4 3/5 31/5 30/8 27/12 28/12",
            2005: "3/1 25/3 28/3 2/5 30/5 29/8 26/12 27/12",
            2006: "2/1 14/4 17/4 1/5 29/5 28/8 25/12 26/12",
            2007: "1/1 6/4 9/4 7/5 28/5 27/8 25/12 26/12",
        },
    )


def test_uk_metals() -> None:
    c = UnitedKingdom(UnitedKingdom.Market.Metals)
    _check_holiday_list(
        c,
        _d(1, 1, 2004),
        _d(31, 12, 2007),
        {
            2004: "1/1 9/4 12/4 3/5 31/5 30/8 27/12 28/12",
            2005: "3/1 25/3 28/3 2/5 30/5 29/8 26/12 27/12",
            2006: "2/1 14/4 17/4 1/5 29/5 28/8 25/12 26/12",
            2007: "1/1 6/4 9/4 7/5 28/5 27/8 25/12 26/12",
        },
    )


def test_italy() -> None:
    c = Italy(ItalyMarket.Settlement)
    _check_holiday_list(
        c,
        _d(1, 1, 2002),
        _d(31, 12, 2004),
        {
            2002: "1/1 1/4 25/4 1/5 15/8 1/11 25/12 26/12",
            2003: "1/1 6/1 21/4 25/4 1/5 2/6 15/8 8/12 25/12 26/12",
            2004: "1/1 6/1 12/4 2/6 1/11 8/12",
        },
    )
    _check_holiday_list(c, _d(1, 1, 1999), _d(31, 12, 1999), {1999: "1/1 6/1 5/4 1/11 8/12 31/12"})
    _check_holiday_list(
        c, _d(1, 1, 2028), _d(31, 12, 2028), {2028: "6/1 17/4 25/4 1/5 2/6 15/8 4/10 1/11 8/12 25/12 26/12"}
    )
    exchange = Italy(ItalyMarket.Exchange)
    _check_holidays(c, {2025: "2/6"})
    _check_business_days(exchange, {2025: "2/6"})


def test_russia() -> None:
    moex = Russia(RussiaMarket.MOEX)
    _check_holiday_list(
        moex,
        _d(1, 1, 2012),
        _d(31, 12, 2016),
        {
            2012: (
                "1/1 2/1 7/1 8/1 14/1 15/1 21/1 22/1 28/1 29/1 4/2 5/2 11/2 12/2 18/2 19/2 23/2 25/2 26/2 "
                "3/3 4/3 8/3 9/3 10/3 17/3 18/3 24/3 25/3 31/3 1/4 7/4 8/4 14/4 15/4 21/4 22/4 29/4 30/4 "
                "1/5 6/5 9/5 13/5 19/5 20/5 26/5 27/5 2/6 3/6 10/6 11/6 12/6 16/6 17/6 23/6 24/6 30/6 1/7 "
                "7/7 8/7 14/7 15/7 21/7 22/7 28/7 29/7 4/8 5/8 11/8 12/8 18/8 19/8 25/8 26/8 1/9 2/9 8/9 "
                "9/9 15/9 16/9 22/9 23/9 29/9 30/9 6/10 7/10 13/10 14/10 20/10 21/10 27/10 28/10 3/11 "
                "4/11 5/11 10/11 11/11 17/11 18/11 24/11 25/11 1/12 2/12 8/12 9/12 15/12 16/12 22/12 "
                "23/12 29/12 30/12 31/12"
            ),
            2013: (
                "1/1 2/1 3/1 4/1 5/1 6/1 7/1 12/1 13/1 19/1 20/1 26/1 27/1 2/2 3/2 9/2 10/2 16/2 17/2 "
                "23/2 24/2 2/3 3/3 8/3 9/3 10/3 16/3 17/3 23/3 24/3 30/3 31/3 6/4 7/4 13/4 14/4 20/4 21/4 "
                "27/4 28/4 1/5 4/5 5/5 9/5 11/5 12/5 18/5 19/5 25/5 26/5 1/6 2/6 8/6 9/6 12/6 15/6 16/6 "
                "22/6 23/6 29/6 30/6 6/7 7/7 13/7 14/7 20/7 21/7 27/7 28/7 3/8 4/8 10/8 11/8 17/8 18/8 "
                "24/8 25/8 31/8 1/9 7/9 8/9 14/9 15/9 21/9 22/9 28/9 29/9 5/10 6/10 12/10 13/10 19/10 "
                "20/10 26/10 27/10 2/11 3/11 4/11 9/11 10/11 16/11 17/11 23/11 24/11 30/11 1/12 7/12 8/12 "
                "14/12 15/12 21/12 22/12 28/12 29/12 31/12"
            ),
            2014: (
                "1/1 2/1 3/1 4/1 5/1 7/1 11/1 12/1 18/1 19/1 25/1 26/1 1/2 2/2 8/2 9/2 15/2 16/2 22/2 "
                "23/2 1/3 2/3 8/3 9/3 10/3 15/3 16/3 22/3 23/3 29/3 30/3 5/4 6/4 12/4 13/4 19/4 20/4 26/4 "
                "27/4 1/5 3/5 4/5 9/5 10/5 11/5 17/5 18/5 24/5 25/5 31/5 1/6 7/6 8/6 12/6 14/6 15/6 21/6 "
                "22/6 28/6 29/6 5/7 6/7 12/7 13/7 19/7 20/7 26/7 27/7 2/8 3/8 9/8 10/8 16/8 17/8 23/8 "
                "24/8 30/8 31/8 6/9 7/9 13/9 14/9 20/9 21/9 27/9 28/9 4/10 5/10 11/10 12/10 18/10 19/10 "
                "25/10 26/10 1/11 2/11 4/11 8/11 9/11 15/11 16/11 22/11 23/11 29/11 30/11 6/12 7/12 13/12 "
                "14/12 20/12 21/12 27/12 28/12 31/12"
            ),
            2015: (
                "1/1 2/1 3/1 4/1 7/1 10/1 11/1 17/1 18/1 24/1 25/1 31/1 1/2 7/2 8/2 14/2 15/2 21/2 22/2 "
                "23/2 28/2 1/3 7/3 8/3 9/3 14/3 15/3 21/3 22/3 28/3 29/3 4/4 5/4 11/4 12/4 18/4 19/4 25/4 "
                "26/4 1/5 2/5 3/5 9/5 10/5 11/5 16/5 17/5 23/5 24/5 30/5 31/5 6/6 7/6 12/6 13/6 14/6 20/6 "
                "21/6 27/6 28/6 4/7 5/7 11/7 12/7 18/7 19/7 25/7 26/7 1/8 2/8 8/8 9/8 15/8 16/8 22/8 23/8 "
                "29/8 30/8 5/9 6/9 12/9 13/9 19/9 20/9 26/9 27/9 3/10 4/10 10/10 11/10 17/10 18/10 24/10 "
                "25/10 31/10 1/11 4/11 7/11 8/11 14/11 15/11 21/11 22/11 28/11 29/11 5/12 6/12 12/12 "
                "13/12 19/12 20/12 26/12 27/12 31/12"
            ),
            2016: (
                "1/1 2/1 3/1 7/1 8/1 9/1 10/1 16/1 17/1 23/1 24/1 30/1 31/1 6/2 7/2 13/2 14/2 21/2 23/2 "
                "27/2 28/2 5/3 6/3 8/3 12/3 13/3 19/3 20/3 26/3 27/3 2/4 3/4 9/4 10/4 16/4 17/4 23/4 24/4 "
                "30/4 1/5 2/5 3/5 7/5 8/5 9/5 14/5 15/5 21/5 22/5 28/5 29/5 4/6 5/6 11/6 12/6 13/6 18/6 "
                "19/6 25/6 26/6 2/7 3/7 9/7 10/7 16/7 17/7 23/7 24/7 30/7 31/7 6/8 7/8 13/8 14/8 20/8 "
                "21/8 27/8 28/8 3/9 4/9 10/9 11/9 17/9 18/9 24/9 25/9 1/10 2/10 8/10 9/10 15/10 16/10 "
                "22/10 23/10 29/10 30/10 4/11 5/11 6/11 12/11 13/11 19/11 20/11 26/11 27/11 3/12 4/12 "
                "10/12 11/12 17/12 18/12 24/12 25/12 30/12 31/12"
            ),
        },
        include_weekends=True,
    )
    settlement = Russia(RussiaMarket.Settlement)
    _check_holidays(settlement, {2012: "6/1"})
    _check_business_days(moex, {2012: "6/1"})


def test_brazil() -> None:
    settlement = Brazil(Brazil.Market.Settlement)
    _check_holiday_list(
        settlement,
        _d(1, 1, 2005),
        _d(31, 12, 2006),
        {
            2005: "7/2 8/2 25/3 21/4 26/5 7/9 12/10 2/11 15/11",
            2006: "27/2 28/2 14/4 21/4 1/5 15/6 7/9 12/10 2/11 15/11 25/12",
        },
    )
    exchange = Brazil(Brazil.Market.Exchange)
    _check_business_days(settlement, {2024: "24/12"})
    _check_holidays(exchange, {2024: "24/12"})


def test_denmark() -> None:
    c = Denmark()
    _check_holiday_list(
        c,
        _d(1, 1, 2020),
        _d(31, 12, 2022),
        {
            2020: "1/1 9/4 10/4 13/4 8/5 21/5 22/5 1/6 5/6 24/12 25/12 31/12",
            2021: "1/1 1/4 2/4 5/4 30/4 13/5 14/5 24/5 24/12 31/12",
            2022: "14/4 15/4 18/4 13/5 26/5 27/5 6/6 26/12",
        },
    )


def test_south_korean_settlement() -> None:
    c = SouthKorea(SouthKorea.Market.Settlement)
    _check_holiday_list(
        c,
        _d(1, 1, 2004),
        _d(31, 12, 2050),
        {
            2004: "1/1 21/1 22/1 23/1 1/3 5/4 15/4 5/5 26/5 27/9 28/9 29/9",
            2005: "8/2 9/2 10/2 1/3 5/4 5/5 6/6 15/8 19/9 3/10",
            2006: "30/1 1/3 1/5 5/5 31/5 6/6 17/7 15/8 3/10 5/10 6/10 25/12",
            2007: "1/1 19/2 1/3 1/5 24/5 6/6 17/7 15/8 24/9 25/9 26/9 3/10 19/12 25/12",
            2008: "1/1 6/2 7/2 8/2 9/4 1/5 5/5 12/5 6/6 15/8 15/9 3/10 25/12",
            2009: "1/1 26/1 27/1 1/5 5/5 2/10 25/12",
            2010: "1/1 15/2 1/3 5/5 21/5 2/6 21/9 22/9 23/9",
            2011: "2/2 3/2 4/2 1/3 5/5 10/5 6/6 15/8 12/9 13/9 3/10",
            2012: "23/1 24/1 1/3 11/4 1/5 28/5 6/6 15/8 1/10 3/10 19/12 25/12",
            2013: "1/1 11/2 1/3 1/5 17/5 6/6 15/8 18/9 19/9 20/9 3/10 9/10 25/12",
            2014: "1/1 30/1 31/1 1/5 5/5 6/5 4/6 6/6 15/8 8/9 9/9 10/9 3/10 9/10 25/12",
            2015: "1/1 18/2 19/2 20/2 1/5 5/5 25/5 14/8 28/9 29/9 9/10 25/12",
            2016: "1/1 8/2 9/2 10/2 1/3 13/4 5/5 6/6 15/8 14/9 15/9 16/9 3/10",
            2017: "27/1 30/1 1/3 1/5 3/5 5/5 9/5 6/6 15/8 3/10 4/10 5/10 6/10 9/10 25/12",
            2018: "1/1 15/2 16/2 1/3 1/5 7/5 22/5 6/6 13/6 15/8 24/9 25/9 26/9 3/10 9/10 25/12",
            2019: "1/1 4/2 5/2 6/2 1/3 1/5 6/5 6/6 15/8 12/9 13/9 3/10 9/10 25/12",
            2020: "1/1 24/1 27/1 15/4 30/4 1/5 5/5 17/8 30/9 1/10 2/10 9/10 25/12",
            2021: "1/1 11/2 12/2 1/3 5/5 19/5 16/8 20/9 21/9 22/9 4/10 11/10",
            2022: "31/1 1/2 2/2 1/3 9/3 5/5 1/6 6/6 15/8 9/9 12/9 3/10 10/10",
            2023: "23/1 24/1 1/3 1/5 5/5 29/5 6/6 15/8 28/9 29/9 2/10 3/10 9/10 25/12",
            2024: "1/1 9/2 12/2 1/3 10/4 1/5 6/5 15/5 6/6 15/8 16/9 17/9 18/9 1/10 3/10 9/10 25/12",
            2025: "1/1 27/1 28/1 29/1 30/1 3/3 1/5 5/5 6/5 6/6 15/8 3/10 6/10 7/10 8/10 9/10 25/12",
            2026: "1/1 16/2 17/2 18/2 2/3 1/5 5/5 25/5 17/8 24/9 25/9 5/10 9/10 25/12",
            2027: "1/1 8/2 9/2 1/3 5/5 13/5 16/8 14/9 15/9 16/9 4/10 11/10 27/12",
            2028: "26/1 27/1 28/1 1/3 1/5 2/5 5/5 6/6 15/8 2/10 3/10 4/10 5/10 9/10 25/12",
            2029: "1/1 12/2 13/2 14/2 1/3 1/5 7/5 21/5 6/6 15/8 21/9 24/9 3/10 9/10 25/12",
            2030: "1/1 4/2 5/2 1/3 1/5 6/5 9/5 6/6 15/8 11/9 12/9 13/9 3/10 9/10 25/12",
            2031: "1/1 22/1 23/1 24/1 3/3 1/5 5/5 28/5 6/6 15/8 30/9 1/10 2/10 3/10 9/10 25/12",
            2032: "1/1 10/2 11/2 12/2 1/3 5/5 17/5 16/8 20/9 21/9 4/10 11/10 27/12",
            2033: "31/1 1/2 2/2 1/3 5/5 6/5 6/6 15/8 7/9 8/9 9/9 3/10 10/10 26/12",
            2034: "20/2 21/2 1/3 1/5 5/5 25/5 6/6 15/8 26/9 27/9 28/9 3/10 9/10 25/12",
            2035: "1/1 7/2 8/2 9/2 1/3 1/5 7/5 15/5 6/6 15/8 17/9 18/9 3/10 9/10 25/12",
            2036: "1/1 28/1 29/1 30/1 3/3 1/5 5/5 6/5 6/6 15/8 3/10 6/10 7/10 9/10 25/12",
            2037: "1/1 16/2 17/2 2/3 1/5 5/5 22/5 17/8 23/9 24/9 25/9 5/10 9/10 25/12",
            2038: "1/1 3/2 4/2 5/2 1/3 5/5 11/5 16/8 13/9 14/9 15/9 4/10 11/10 27/12",
            2039: "24/1 25/1 26/1 1/3 2/5 5/5 6/6 15/8 3/10 4/10 5/10 10/10 26/12",
            2040: "13/2 14/2 1/3 1/5 7/5 18/5 6/6 15/8 20/9 21/9 3/10 9/10 25/12",
            2041: "1/1 31/1 1/2 1/3 1/5 6/5 7/5 6/6 15/8 9/9 10/9 11/9 3/10 9/10 25/12",
            2042: "1/1 21/1 22/1 23/1 3/3 1/5 5/5 26/5 6/6 15/8 29/9 30/9 3/10 9/10 25/12",
            2043: "1/1 9/2 10/2 11/2 2/3 1/5 5/5 18/5 17/8 16/9 17/9 18/9 5/10 9/10 25/12",
            2044: "1/1 29/1 1/2 1/3 5/5 6/5 6/6 15/8 3/10 4/10 5/10 6/10 10/10 26/12",
            2045: "16/2 17/2 1/3 1/5 5/5 24/5 6/6 15/8 25/9 26/9 27/9 3/10 9/10 25/12",
            2046: "1/1 5/2 6/2 7/2 1/3 1/5 7/5 14/5 6/6 15/8 14/9 17/9 3/10 9/10 25/12",
            2047: "1/1 25/1 28/1 1/3 1/5 2/5 6/5 6/6 15/8 3/10 4/10 7/10 9/10 25/12",
            2048: "1/1 13/2 14/2 2/3 1/5 5/5 20/5 17/8 21/9 22/9 23/9 5/10 9/10 25/12",
            2049: "1/1 1/2 2/2 3/2 1/3 5/5 10/5 16/8 10/9 13/9 4/10 11/10 27/12",
            2050: "24/1 25/1 1/3 5/5 30/5 6/6 15/8 29/9 30/9 3/10 10/10 26/12",
        },
    )


def test_korea_stock_exchange() -> None:
    c = SouthKorea(SouthKorea.Market.KRX)
    _check_holiday_list(
        c,
        _d(1, 1, 2004),
        _d(31, 12, 2050),
        {
            2004: "1/1 21/1 22/1 23/1 1/3 5/4 15/4 5/5 26/5 27/9 28/9 29/9 31/12",
            2005: "8/2 9/2 10/2 1/3 5/4 5/5 6/6 15/8 19/9 3/10 30/12",
            2006: "30/1 1/3 1/5 5/5 31/5 6/6 17/7 15/8 3/10 5/10 6/10 25/12 29/12",
            2007: "1/1 19/2 1/3 1/5 24/5 6/6 17/7 15/8 24/9 25/9 26/9 3/10 19/12 25/12 31/12",
            2008: "1/1 6/2 7/2 8/2 9/4 1/5 5/5 12/5 6/6 15/8 15/9 3/10 25/12 31/12",
            2009: "1/1 26/1 27/1 1/5 5/5 2/10 25/12 31/12",
            2010: "1/1 15/2 1/3 5/5 21/5 2/6 21/9 22/9 23/9 31/12",
            2011: "2/2 3/2 4/2 1/3 5/5 10/5 6/6 15/8 12/9 13/9 3/10 30/12",
            2012: "23/1 24/1 1/3 11/4 1/5 28/5 6/6 15/8 1/10 3/10 19/12 25/12 31/12",
            2013: "1/1 11/2 1/3 1/5 17/5 6/6 15/8 18/9 19/9 20/9 3/10 9/10 25/12 31/12",
            2014: "1/1 30/1 31/1 1/5 5/5 6/5 4/6 6/6 15/8 8/9 9/9 10/9 3/10 9/10 25/12 31/12",
            2015: "1/1 18/2 19/2 20/2 1/5 5/5 25/5 14/8 28/9 29/9 9/10 25/12 31/12",
            2016: "1/1 8/2 9/2 10/2 1/3 13/4 5/5 6/5 6/6 15/8 14/9 15/9 16/9 3/10 30/12",
            2017: "27/1 30/1 1/3 1/5 3/5 5/5 9/5 6/6 15/8 2/10 3/10 4/10 5/10 6/10 9/10 25/12 29/12",
            2018: "1/1 15/2 16/2 1/3 1/5 7/5 22/5 6/6 13/6 15/8 24/9 25/9 26/9 3/10 9/10 25/12 31/12",
            2019: "1/1 4/2 5/2 6/2 1/3 1/5 6/5 6/6 15/8 12/9 13/9 3/10 9/10 25/12 31/12",
            2020: "1/1 24/1 27/1 15/4 30/4 1/5 5/5 17/8 30/9 1/10 2/10 9/10 25/12 31/12",
            2021: "1/1 11/2 12/2 1/3 5/5 19/5 16/8 20/9 21/9 22/9 4/10 11/10 31/12",
            2022: "31/1 1/2 2/2 1/3 9/3 5/5 1/6 6/6 15/8 9/9 12/9 3/10 10/10 30/12",
            2023: "23/1 24/1 1/3 1/5 5/5 29/5 6/6 15/8 28/9 29/9 2/10 3/10 9/10 25/12 29/12",
            2024: "1/1 9/2 12/2 1/3 10/4 1/5 6/5 15/5 6/6 15/8 16/9 17/9 18/9 1/10 3/10 9/10 25/12 31/12",
            2025: "1/1 27/1 28/1 29/1 30/1 3/3 1/5 5/5 6/5 6/6 15/8 3/10 6/10 7/10 8/10 9/10 25/12 31/12",
            2026: "1/1 16/2 17/2 18/2 2/3 1/5 5/5 25/5 17/8 24/9 25/9 5/10 9/10 25/12 31/12",
            2027: "1/1 8/2 9/2 1/3 5/5 13/5 16/8 14/9 15/9 16/9 4/10 11/10 27/12 31/12",
            2028: "26/1 27/1 28/1 1/3 1/5 2/5 5/5 6/6 15/8 2/10 3/10 4/10 5/10 9/10 25/12 29/12",
            2029: "1/1 12/2 13/2 14/2 1/3 1/5 7/5 21/5 6/6 15/8 21/9 24/9 3/10 9/10 25/12 31/12",
            2030: "1/1 4/2 5/2 1/3 1/5 6/5 9/5 6/6 15/8 11/9 12/9 13/9 3/10 9/10 25/12 31/12",
            2031: "1/1 22/1 23/1 24/1 3/3 1/5 5/5 28/5 6/6 15/8 30/9 1/10 2/10 3/10 9/10 25/12 31/12",
            2032: "1/1 10/2 11/2 12/2 1/3 5/5 17/5 16/8 20/9 21/9 4/10 11/10 27/12 31/12",
            2033: "31/1 1/2 2/2 1/3 5/5 6/5 6/6 15/8 7/9 8/9 9/9 3/10 10/10 26/12 30/12",
            2034: "20/2 21/2 1/3 1/5 5/5 25/5 6/6 15/8 26/9 27/9 28/9 3/10 9/10 25/12 29/12",
            2035: "1/1 7/2 8/2 9/2 1/3 1/5 7/5 15/5 6/6 15/8 17/9 18/9 3/10 9/10 25/12 31/12",
            2036: "1/1 28/1 29/1 30/1 3/3 1/5 5/5 6/5 6/6 15/8 3/10 6/10 7/10 9/10 25/12 31/12",
            2037: "1/1 16/2 17/2 2/3 1/5 5/5 22/5 17/8 23/9 24/9 25/9 5/10 9/10 25/12 31/12",
            2038: "1/1 3/2 4/2 5/2 1/3 5/5 11/5 16/8 13/9 14/9 15/9 4/10 11/10 27/12 31/12",
            2039: "24/1 25/1 26/1 1/3 2/5 5/5 6/6 15/8 3/10 4/10 5/10 10/10 26/12 30/12",
            2040: "13/2 14/2 1/3 1/5 7/5 18/5 6/6 15/8 20/9 21/9 3/10 9/10 25/12 31/12",
            2041: "1/1 31/1 1/2 1/3 1/5 6/5 7/5 6/6 15/8 9/9 10/9 11/9 3/10 9/10 25/12 31/12",
            2042: "1/1 21/1 22/1 23/1 3/3 1/5 5/5 26/5 6/6 15/8 29/9 30/9 3/10 9/10 25/12 31/12",
            2043: "1/1 9/2 10/2 11/2 2/3 1/5 5/5 18/5 17/8 16/9 17/9 18/9 5/10 9/10 25/12 31/12",
            2044: "1/1 29/1 1/2 1/3 5/5 6/5 6/6 15/8 3/10 4/10 5/10 6/10 10/10 26/12 30/12",
            2045: "16/2 17/2 1/3 1/5 5/5 24/5 6/6 15/8 25/9 26/9 27/9 3/10 9/10 25/12 29/12",
            2046: "1/1 5/2 6/2 7/2 1/3 1/5 7/5 14/5 6/6 15/8 14/9 17/9 3/10 9/10 25/12 31/12",
            2047: "1/1 25/1 28/1 1/3 1/5 2/5 6/5 6/6 15/8 3/10 4/10 7/10 9/10 25/12 31/12",
            2048: "1/1 13/2 14/2 2/3 1/5 5/5 20/5 17/8 21/9 22/9 23/9 5/10 9/10 25/12 31/12",
            2049: "1/1 1/2 2/2 3/2 1/3 5/5 10/5 16/8 10/9 13/9 4/10 11/10 27/12 31/12",
            2050: "24/1 25/1 1/3 5/5 30/5 6/6 15/8 29/9 30/9 3/10 10/10 26/12 30/12",
        },
    )


def test_hong_kong() -> None:
    calendar = HongKong(HongKong.Market.HKEx)
    assert calendar.name() == "Hong Kong stock exchange"
    _check_holidays(calendar, {2024: "6/1 7/1 1/1 29/3 1/4 1/5 1/7 1/10 25/12 26/12"})
    _check_business_days(calendar, {2024: "2/1"})
    _check_holidays(calendar, {2004: "22/1 5/4", 2006: "2/1"})
    _check_holiday_list(
        calendar,
        _d(1, 1, 2026),
        _d(31, 12, 2026),
        {
            2026: "1/1 17/2 18/2 19/2 3/4 6/4 7/4 1/5 25/5 19/6 1/7 1/10 19/10 25/12",
        },
    )
    _check_holidays(
        calendar,
        {
            2004: "23/1 26/5",
            2005: "9/2",
            2006: "5/5",
            2007: "17/2",
            2008: "12/5",
            2009: "4/4",
            2010: "21/5",
            2011: "3/2",
            2012: "10/5",
            2013: "17/5",
            2014: "31/1",
            2015: "19/2",
            2016: "8/2",
            2017: "3/5",
            2018: "16/2",
            2019: "5/2",
            2020: "30/4",
            2021: "12/2",
            2022: "1/2",
            2023: "5/4",
            2024: "15/5",
            2025: "5/5",
        },
    )


def test_argentina_calendar() -> None:
    calendar = Argentina()
    _check_holidays(calendar, {2024: "1/1 28/3 29/3 17/6 19/8 24/12"})
    _check_business_days(calendar, {2024: "2/1"})


def test_indonesia_calendar() -> None:
    calendar = Indonesia(Indonesia.Market.IDX)
    _check_holidays(calendar, {2024: "1/1 29/3 1/5 1/6 17/8 25/12", 2005: "21/1"})
    _check_business_days(calendar, {2024: "2/1"})
    _check_holidays(
        calendar,
        {
            2005: "9/2 11/3 24/5",
            2006: "10/1 30/3 24/10",
            2007: "19/3 20/12",
            2008: "7/2 30/9",
            2009: "26/1 18/9",
            2011: "3/2",
            2012: "23/1",
            2013: "24/1",
            2014: "14/1",
            2015: "19/2",
            2016: "8/2",
            2017: "2/1",
            2018: "16/2",
            2019: "5/2",
            2020: "25/3",
            2021: "12/2",
            2022: "1/2",
            2023: "23/1",
            2024: "8/2",
            2025: "27/1",
            2026: "16/1",
        },
    )


def test_taiwan_calendar() -> None:
    calendar = Taiwan(TaiwanMarket.TSEC)
    _check_holidays(calendar, {2024: "1/1 28/2 1/5 10/10 9/2", 2002: "9/2"})
    _check_business_days(calendar, {2024: "2/1"})
    _check_holidays(
        calendar,
        {
            2003: "4/6",
            2004: "21/1",
            2005: "9/2",
            2006: "5/4",
            2007: "19/2",
            2008: "7/2",
            2009: "26/1",
            2010: "13/1",
            2011: "2/2",
            2012: "23/1",
            2013: "11/2",
            2014: "31/1",
            2015: "18/2",
            2016: "8/2",
            2017: "27/1",
            2018: "16/2",
            2019: "5/2",
            2020: "27/1",
            2021: "12/2",
            2022: "1/2",
            2023: "23/1",
            2025: "27/1",
            2026: "16/2",
        },
    )


def test_thailand_calendar() -> None:
    calendar = Thailand()
    _check_holidays(calendar, {2024: "1/1", 2019: "15/4"})
    _check_business_days(calendar, {2020: "15/4"})
    _check_holidays(calendar, {2020: "4/5", 2024: "3/6 29/7 14/10"})
    _check_business_days(calendar, {2024: "2/1"})
    _check_holidays(
        calendar,
        {
            2001: "5/5",
            2005: "23/2 23/5 22/7",
            2006: "13/2 12/6 11/7",
            2007: "5/3 31/5 24/12",
            2008: "21/2 19/5 17/7",
            2009: "9/2",
            2010: "1/3",
            2011: "18/2",
            2012: "2/1 7/5 4/6",
            2013: "6/5 23/10",
            2014: "14/2",
            2015: "4/3",
            2016: "22/2",
            2017: "13/2",
            2018: "1/3",
            2019: "4/5 3/6",
            2021: "12/2",
            2022: "16/2",
            2023: "6/3",
        },
    )


def test_turkey_calendar() -> None:
    calendar = Turkey()
    assert calendar.name() == "Turkey"
    _check_holidays(calendar, {2024: "1/1 23/4 1/5 19/5 15/7 30/8 29/10"})
    _check_business_days(calendar, {2024: "2/1"})
    _check_holidays(
        calendar,
        {
            2004: "1/2",
            2005: "19/1",
            2006: "10/1",
            2007: "2/1",
            2008: "30/9",
            2009: "20/9",
            2010: "9/9",
            2011: "9/11",
            2012: "18/8",
            2013: "7/8",
            2014: "27/7",
            2015: "17/7",
            2016: "5/7",
            2017: "25/6",
            2018: "15/6",
            2019: "4/6",
            2020: "24/5",
            2021: "13/5",
            2022: "2/5",
            2023: "21/4",
            2024: "10/4",
            2025: "31/3",
            2026: "20/3",
        },
    )


def test_botswana_calendar() -> None:
    calendar = Botswana()
    _check_holidays(calendar, {2024: "1/5"})
    _check_business_days(calendar, {2024: "2/5"})


def test_czech_republic_calendar() -> None:
    calendar = CzechRepublic(CzechRepublicMarket.PSE)
    _check_holidays(calendar, {2024: "28/10"})
    _check_business_days(calendar, {2024: "29/10"})


def test_finland_calendar() -> None:
    calendar = Finland()
    _check_holidays(calendar, {2024: "6/12"})
    _check_business_days(calendar, {2024: "5/12"})


def test_hungary_calendar() -> None:
    calendar = Hungary()
    _check_holidays(calendar, {2024: "15/3"})
    _check_business_days(calendar, {2024: "14/3"})


def test_iceland_calendar() -> None:
    calendar = Iceland(IcelandMarket.ICEX)
    _check_holidays(calendar, {2024: "17/6"})
    _check_business_days(calendar, {2024: "18/6"})


def test_norway_calendar() -> None:
    calendar = Norway()
    _check_holidays(calendar, {2024: "17/5"})
    _check_business_days(calendar, {2024: "16/5"})


def test_poland_calendars() -> None:
    settlement = Poland(PolandMarket.Settlement)
    exchange = Poland(PolandMarket.WSE)
    _check_holidays(settlement, {2025: "6/1"})
    _check_holidays(exchange, {2025: "6/1"})
    _check_business_days(settlement, {2025: "7/1"})
    _check_business_days(exchange, {2025: "7/1"})


def test_slovakia_calendar() -> None:
    calendar = Slovakia(SlovakiaMarket.BSSE)
    _check_holidays(calendar, {2025: "1/9"})
    _check_business_days(calendar, {2025: "2/9"})


def test_south_africa_calendar() -> None:
    calendar = SouthAfrica()
    _check_holidays(calendar, {2024: "16/12"})
    _check_business_days(calendar, {2024: "17/12"})


def test_sweden_calendar() -> None:
    calendar = Sweden()
    _check_holidays(calendar, {2024: "6/6"})
    _check_business_days(calendar, {2024: "7/6"})


def test_ukraine_calendar() -> None:
    calendar = Ukraine(UkraineMarket.USE)
    _check_holidays(calendar, {2024: "14/10"})
    _check_business_days(calendar, {2024: "15/10"})


def test_singapore_calendar() -> None:
    calendar = Singapore()
    _check_holidays(calendar, {2024: "1/1 29/3 1/5 9/8 25/12"})
    _check_business_days(calendar, {2024: "2/1"})


def test_austria_calendars() -> None:
    settlement = Austria(AustriaMarket.Settlement)
    exchange = Austria(AustriaMarket.Exchange)
    _check_holidays(settlement, {2024: "1/1 1/5 26/10"})
    _check_holidays(exchange, {2024: "29/3 24/12"})
    _check_business_days(exchange, {2024: "2/1"})


def test_france_calendars() -> None:
    settlement = France(FranceMarket.Settlement)
    exchange = France(FranceMarket.Exchange)
    _check_holidays(settlement, {2024: "1/1 1/5 14/7"})
    _check_holidays(exchange, {2024: "29/3 24/12"})
    _check_business_days(exchange, {2024: "2/1"})


def test_romania_calendars() -> None:
    public_calendar = Romania(RomaniaMarket.Public)
    exchange = Romania(RomaniaMarket.BVB)
    _check_holidays(public_calendar, {2024: "1/1 24/1 1/5 1/6"})
    _check_holidays(exchange, {2014: "1/1"})
    _check_business_days(exchange, {2024: "3/1"})


def test_australia_calendars() -> None:
    settlement = Australia(Australia.Market.Settlement)
    exchange = Australia(Australia.Market.ASX)
    _check_holidays(settlement, {2024: "1/1 26/1 25/4"})
    _check_holidays(exchange, {2024: "29/3 10/6"})
    _check_business_days(exchange, {2024: "2/1"})


def test_canada_calendars() -> None:
    settlement = Canada(Canada.Market.Settlement)
    exchange = Canada(Canada.Market.TSX)
    _check_holidays(settlement, {2024: "1/1 19/2 1/7"})
    _check_holidays(exchange, {2024: "29/3"})
    _check_business_days(exchange, {2024: "11/11 2/1"})


def test_chile_calendar() -> None:
    calendar = Chile()
    _check_holidays(calendar, {2024: "1/1 29/3 21/5 18/9 19/9"})
    _check_business_days(calendar, {2024: "2/1"})


def test_switzerland_calendar() -> None:
    calendar = Switzerland()
    _check_holidays(calendar, {2024: "1/1 2/1 29/3 1/5 1/8"})
    _check_business_days(calendar, {2024: "3/1"})


def test_china_sse() -> None:
    c = China(China.Market.SSE)
    _check_holiday_list(
        c,
        _d(1, 1, 2014),
        _d(31, 12, 2026),
        {
            2014: "1/1 31/1 3/2 4/2 5/2 6/2 7/4 1/5 2/5 2/6 8/9 1/10 2/10 3/10 6/10 7/10",
            2015: "1/1 2/1 18/2 19/2 20/2 23/2 24/2 6/4 1/5 22/6 3/9 4/9 1/10 2/10 5/10 6/10 7/10",
            2016: "1/1 8/2 9/2 10/2 11/2 12/2 4/4 2/5 9/6 10/6 15/9 16/9 3/10 4/10 5/10 6/10 7/10",
            2017: "2/1 27/1 30/1 31/1 1/2 2/2 3/4 4/4 1/5 29/5 30/5 2/10 3/10 4/10 5/10 6/10",
            2018: "1/1 15/2 16/2 19/2 20/2 21/2 5/4 6/4 30/4 1/5 18/6 24/9 1/10 2/10 3/10 4/10 5/10 31/12",
            2019: "1/1 4/2 5/2 6/2 7/2 8/2 5/4 1/5 2/5 3/5 7/6 13/9 1/10 2/10 3/10 4/10 7/10",
            2020: (
                "1/1 24/1 27/1 28/1 29/1 30/1 31/1 6/4 1/5 4/5 5/5 25/6 26/6 1/10 2/10 5/10 6/10 7/10 8/10"
            ),
            2021: "1/1 11/2 12/2 15/2 16/2 17/2 5/4 3/5 4/5 5/5 14/6 20/9 21/9 1/10 4/10 5/10 6/10 7/10",
            2022: "3/1 31/1 1/2 2/2 3/2 4/2 4/4 5/4 2/5 3/5 4/5 3/6 12/9 3/10 4/10 5/10 6/10 7/10",
            2023: "2/1 23/1 24/1 25/1 26/1 27/1 5/4 1/5 2/5 3/5 22/6 23/6 29/9 2/10 3/10 4/10 5/10 6/10",
            2024: (
                "1/1 9/2 12/2 13/2 14/2 15/2 16/2 4/4 5/4 1/5 2/5 3/5 10/6 16/9 17/9 1/10 2/10 3/10 4/10 7/10"
            ),
            2025: "1/1 28/1 29/1 30/1 31/1 3/2 4/2 4/4 1/5 2/5 5/5 2/6 1/10 2/10 3/10 6/10 7/10 8/10",
            2026: "1/1 2/1 16/2 17/2 18/2 19/2 20/2 23/2 6/4 1/5 4/5 5/5 19/6 25/9 1/10 2/10 5/10 6/10 7/10",
        },
    )


def test_china_ib() -> None:
    c = China(China.Market.IB)
    days = c.business_day_list(_d(1, 1, 2014), _d(31, 12, 2026))
    assert [d for d in days if c.is_weekend(d.weekday())] == _dates(
        {
            2014: "26/1 8/2 4/5 28/9 11/10",
            2015: "4/1 15/2 28/2 6/9 10/10",
            2016: "6/2 14/2 12/6 18/9 8/10 9/10",
            2017: "22/1 4/2 1/4 27/5 30/9",
            2018: "11/2 24/2 8/4 28/4 29/9 30/9 29/12",
            2019: "2/2 3/2 28/4 5/5 29/9 12/10",
            2020: "19/1 26/4 9/5 28/6 27/9 10/10",
            2021: "7/2 20/2 25/4 8/5 18/9 26/9 9/10",
            2022: "29/1 30/1 2/4 24/4 7/5 8/10 9/10",
            2023: "28/1 29/1 23/4 6/5 25/6 7/10 8/10",
            2024: "4/2 18/2 7/4 28/4 11/5 14/9 29/9 12/10",
            2025: "26/1 8/2 27/4 28/9 11/10",
            2026: "4/1 14/2 28/2 9/5 20/9 10/10",
        }
    )


def test_mexico_inauguration_day() -> None:
    mexico = Mexico()
    _check_holidays(
        mexico,
        {
            2024: "1/10",
            2030: "1/10",
            2036: "1/10",
            2042: "1/10",
            2048: "1/10",
        },
    )
    _check_business_days(
        mexico,
        {
            2018: "1/10",
            2025: "1/10",
            2026: "1/10",
            2027: "1/10",
            2029: "1/10",
            2031: "1/10",
            2032: "1/10",
            2035: "1/10",
        },
    )


def test_new_zealand() -> None:
    auckland = NewZealand(NewZealand.Market.Auckland)
    wellington = NewZealand(NewZealand.Market.Wellington)
    for calendar in (auckland, wellington):
        _check_holidays(
            calendar,
            {
                2025: "1/1 2/1",
                2023: "1/1 2/1 3/1",
                2022: "1/1 2/1 3/1 4/1 25/12 26/12 27/12 7/2",
                2027: "1/1 2/1 3/1 4/1",
                2024: "25/12 26/12",
                2021: "25/12 26/12 27/12 28/12 8/2 26/4",
                2026: "25/12 26/12 27/12 28/12",
                2020: "27/4",
            },
        )
        _check_business_days(
            calendar,
            {
                2025: "3/1",
                2023: "4/1",
                2022: "5/1 28/12",
                2027: "5/1",
                2024: "27/12",
                2021: "29/12",
                2026: "29/12",
                2010: "8/2 26/4",
                2011: "7/2",
                2009: "27/4",
            },
        )
    _check_business_days(auckland, {2024: "22/1"})
    _check_holidays(wellington, {2024: "22/1"})
    _check_holidays(auckland, {2024: "29/1"})
    _check_business_days(wellington, {2024: "29/1"})
    _check_business_days(auckland, {2026: "19/1"})
    _check_holidays(wellington, {2026: "19/1"})
    _check_holidays(auckland, {2026: "26/1"})
    _check_business_days(wellington, {2026: "26/1"})
    _check_business_days(auckland, {2027: "25/1"})
    _check_holidays(wellington, {2027: "25/1"})
    _check_holidays(auckland, {2027: "1/2"})
    _check_business_days(wellington, {2027: "1/2"})


def test_tase_calendar() -> None:
    c = Israel(IsraelMarket.TASE)

    # The weekend changed in 2026: the calendar alone cannot leave it out.
    def holidays(year: int) -> list[Date]:
        days = c.holiday_list(_d(1, 1, year), _d(31, 12, year), include_weekends=True)
        old_weekend = (Weekday.Friday, Weekday.Saturday)
        new_weekend = (Weekday.Saturday, Weekday.Sunday)
        return [d for d in days if d.weekday() not in (new_weekend if d >= _d(5, 1, 2026) else old_weekend)]

    assert holidays(2013) == _dates(
        {
            2013: "24/2 25/3 26/3 31/3 1/4 15/4 16/4 14/5 15/5 16/7 4/9 5/9 18/9 19/9 25/9 26/9",
        }
    )
    assert holidays(2025) == _dates(
        {
            2025: "13/4 30/4 1/5 2/6 3/8 23/9 24/9 1/10 2/10 6/10 7/10 13/10 14/10",
        }
    )


def test_shir_calendar() -> None:
    c = Israel(IsraelMarket.SHIR)
    _check_holiday_list(
        c,
        _d(5, 5, 2022),
        _d(31, 12, 2025),
        {
            2022: "5/5 3/6 26/9 27/9 4/10 5/10 10/10 17/10 1/11 26/12",
            2023: "2/1 7/3 8/3 5/4 6/4 7/4 10/4 12/4 26/4 26/5 29/5 27/7 15/9 25/9 25/12 26/12",
            2024: (
                "1/1 27/2 25/3 29/3 22/4 23/4 29/4 14/5 27/5 12/6 13/8 2/10 3/10 4/10 11/10 17/10 24/10 "
                "25/12 26/12"
            ),
            2025: "1/1 14/3 18/4 1/5 26/5 2/6 22/9 23/9 24/9 1/10 2/10 7/10 14/10 25/12 26/12",
        },
    )


def test_telbor_calendar() -> None:
    c = Israel(IsraelMarket.Telbor)
    _check_holiday_list(
        c,
        _d(5, 5, 2022),
        _d(31, 12, 2025),
        {
            2022: "5/5 30/5 26/9 27/9 5/10 10/10 17/10 26/12",
            2023: "7/3 8/3 5/4 6/4 12/4 26/4 26/5 29/5 27/7 25/9 25/12 26/12",
            2024: "1/1 25/3 22/4 23/4 29/4 14/5 27/5 12/6 13/8 3/10 4/10 17/10 24/10 25/12 26/12",
            2025: "1/1 14/3 1/5 26/5 2/6 23/9 24/9 2/10 7/10 14/10 25/12 26/12",
        },
    )


@pytest.mark.parametrize(
    ("include_first", "include_last", "expected"),
    [
        (True, False, (1, 321, 152, 251, 252, 10, 48, 42, -38, 38, 51, 0, 1, 2, 0)),
        (False, True, (1, 321, 152, 251, 252, 10, 48, 42, -38, 38, 51, 0, 1, 1, 0)),
        (True, True, (2, 322, 153, 252, 253, 11, 49, 43, -39, 39, 52, 1, 2, 2, 0)),
        (False, False, (0, 320, 151, 250, 251, 9, 47, 41, -37, 37, 50, 0, 0, 1, 0)),
    ],
)
def test_business_days_between(include_first: bool, include_last: bool, expected: tuple[int, ...]) -> None:
    dates = _dates(
        {
            2002: "1/2 4/2",
            2003: "16/5 17/12",
            2004: "17/12",
            2005: "19/12",
            2006: "2/1 13/3 15/5 17/3 15/5 26/7 26/7 27/7 29/7 29/7",
        }
    )
    calendar = Brazil()
    calculated = tuple(
        calendar.business_days_between(first, last, include_first, include_last)
        for first, last in itertools.pairwise(dates)
    )
    assert calculated == expected


def test_malta() -> None:
    c = Malta()
    _check_holiday_list(
        c,
        _d(1, 1, 2026),
        _d(31, 12, 2027),
        {
            2026: "1/1 10/2 19/3 31/3 6/4 29/6 8/9 21/9 8/12 13/12 24/12 31/12",
            2027: "10/2 29/3 31/3 29/6 15/8 8/9 21/9 8/12 13/12 26/12",
        },
    )


def test_montenegro() -> None:
    c = Montenegro()
    _check_holiday_list(
        c,
        _d(1, 1, 2026),
        _d(31, 12, 2027),
        {
            2026: "1/1 2/1 1/5 21/5 22/5 13/7 14/7 13/11",
            2027: "1/1 21/5 13/7 14/7",
        },
    )


def test_north_macedonia() -> None:
    c = NorthMacedonia()
    _check_holiday_list(
        c,
        _d(1, 1, 2026),
        _d(31, 12, 2027),
        {
            2026: "1/1 7/1 20/3 13/4 1/5 27/5 8/9 23/10 8/12",
            2027: "1/1 7/1 10/3 3/5 17/5 24/5 2/8 8/9 11/10 8/12",
        },
    )


def test_north_macedonia_ramazan_bajram() -> None:
    c = NorthMacedonia()
    _check_holidays(
        c,
        {
            2026: "20/3",
            2027: "10/3",
            2028: "27/2",
            2029: "15/2",
            2030: "5/2",
            2031: "25/1",
            2032: "14/1",
            2033: "2/1 23/12",
            2034: "12/12",
            2035: "1/12",
            2036: "19/11",
        },
    )


def test_north_macedonia_kurban_bajram() -> None:
    c = NorthMacedonia()
    _check_holidays(
        c,
        {
            2026: "27/5",
            2027: "17/5",
            2028: "5/5",
            2029: "24/4",
            2030: "13/4",
            2031: "3/4",
            2032: "22/3",
            2033: "11/3",
            2034: "28/2",
            2035: "18/2",
            2036: "7/2",
            2037: "27/1",
            2038: "16/1",
            2039: "5/1 26/12",
            2040: "15/12",
        },
    )


def test_serbia() -> None:
    c = Serbia()
    _check_holiday_list(
        c,
        _d(1, 1, 2026),
        _d(31, 12, 2027),
        {
            2026: "1/1 2/1 7/1 16/2 3/4 6/4 1/5 11/11 31/12",
            2027: "1/1 7/1 15/2 16/2 26/3 29/3 11/11 31/12",
        },
    )


def test_saudi_arabia_founding_day_and_eid_holidays() -> None:
    saudi = SaudiArabia()
    _check_holidays(saudi, {2025: "23/2", 2026: "22/2"})
    _check_business_days(saudi, {2026: "19/2"})
    _check_holidays(saudi, {2015: "21/7"})
    _check_business_days(saudi, {2015: "16/7 22/7"})
    _check_holidays(saudi, {2015: "22/9"})
    _check_business_days(saudi, {2015: "21/9 28/9"})
    _check_holidays(saudi, {2025: "5/6 10/6"})
    _check_business_days(saudi, {2025: "4/6 11/6"})
    _check_holidays(saudi, {2026: "20/3"})
    _check_business_days(saudi, {2026: "16/3 24/3"})
    _check_holidays(saudi, {2026: "25/5"})
    _check_business_days(saudi, {2026: "21/5 31/5"})


def test_slovenia() -> None:
    c = Slovenia()
    _check_holiday_list(
        c,
        _d(1, 1, 2026),
        _d(31, 12, 2027),
        {
            2026: "1/1 2/1 3/4 6/4 1/5 25/6 24/12 25/12 31/12",
            2027: "1/1 26/3 29/3 25/6 24/12 31/12",
        },
    )


def test_croatia() -> None:
    c = Croatia()
    _check_holiday_list(
        c,
        _d(1, 1, 2026),
        _d(31, 12, 2027),
        {
            2026: "1/1 6/1 3/4 6/4 1/5 4/6 22/6 5/8 18/11 24/12 25/12 31/12",
            2027: "1/1 6/1 26/3 29/3 27/5 22/6 5/8 18/11 24/12 31/12",
        },
    )


def test_malaysia() -> None:
    c = Malaysia()
    _check_holiday_list(
        c,
        _d(1, 1, 2024),
        _d(31, 12, 2025),
        {
            2024: "1/1 25/1 1/2 12/2 28/3 10/4 11/4 1/5 22/5 3/6 17/6 8/7 16/9 31/10 25/12",
            2025: "1/1 29/1 30/1 11/2 18/3 31/3 1/4 1/5 12/5 2/6 27/6 1/9 5/9 15/9 16/9 20/10 25/12",
        },
    )


def test_malaysia_variable_holidays() -> None:
    c = Malaysia()
    _check_holidays(
        c,
        {
            2015: "3/2 19/2",
            2016: "24/1 8/2",
            2017: "9/2 28/1",
            2018: "31/1 16/2",
            2019: "21/1 5/2",
            2020: "9/2 25/1",
            2021: "28/1 12/2",
            2022: "18/1 1/2",
            2023: "5/2 22/1",
            2024: "25/1 10/2",
            2025: "11/2 29/1",
            2027: "22/1 6/2",
            2026: "17/2",
        },
    )


def test_malaysia_fixed_holidays_outside_tabulated_range() -> None:
    c = Malaysia()
    _check_holidays(c, {2035: "1/1 1/2 1/5 31/8 25/12 16/9"})
    _check_business_days(c, {2009: "16/9"})


def test_philippines() -> None:
    c = Philippines()
    _check_holiday_list(
        c,
        _d(1, 1, 2024),
        _d(31, 12, 2026),
        {
            2024: "1/1 9/2 28/3 29/3 9/4 10/4 1/5 12/6 17/6 24/7 23/8 26/8 1/11 24/12 25/12 30/12 31/12",
            2025: (
                "1/1 29/1 1/4 9/4 17/4 18/4 1/5 12/5 6/6 12/6 21/8 25/8 31/10 8/12 24/12 25/12 30/12 31/12"
            ),
            2026: (
                "1/1 17/2 20/3 2/4 3/4 9/4 1/5 27/5 12/6 21/8 31/8 2/11 30/11 8/12 24/12 25/12 30/12 31/12"
            ),
        },
    )


def test_philippines_transferred_holidays() -> None:
    c = Philippines()
    _check_holidays(c, {2023: "10/4"})
    _check_business_days(c, {2023: "30/11"})
    _check_holidays(c, {2023: "27/11"})
    _check_business_days(c, {2024: "21/8"})
    _check_holidays(c, {2024: "23/8"})
    _check_business_days(c, {2021: "31/12"})
    _check_holidays(c, {2020: "31/12", 2022: "25/2", 2023: "24/2"})
    _check_business_days(c, {2025: "25/2"})
    _check_holidays(c, {2020: "17/3 18/3"})
    _check_business_days(c, {2020: "19/3"})


def test_philippines_fixed_holidays_outside_tabulated_range() -> None:
    c = Philippines()
    _check_holidays(c, {2035: "1/1 9/4 1/5 12/6 21/8 27/8 1/11 30/11 25/12 31/12"})
    _check_business_days(c, {2035: "20/8", 2003: "21/8", 2015: "8/12"})


def test_uzbekistan() -> None:
    c = Uzbekistan()
    _check_holiday_list(
        c,
        _d(1, 1, 2026),
        _d(31, 12, 2027),
        {
            2026: "1/1 20/3 27/5 1/9 1/10 8/12",
            2027: "1/1 8/3 10/3 17/5 1/9 1/10 8/12",
        },
    )


def test_uzbekistan_ramazon_hayit() -> None:
    c = Uzbekistan()
    _check_holidays(
        c,
        {
            2026: "20/3",
            2027: "10/3",
            2028: "27/2",
            2029: "15/2",
            2030: "5/2",
            2031: "25/1",
            2032: "14/1",
            2033: "2/1 23/12",
            2034: "12/12",
            2035: "1/12",
            2036: "19/11",
        },
    )


def test_uzbekistan_qurbon_hayit() -> None:
    c = Uzbekistan()
    _check_holidays(
        c,
        {
            2026: "27/5",
            2027: "17/5",
            2028: "5/5",
            2029: "24/4",
            2030: "13/4",
            2031: "3/4",
            2032: "22/3",
            2033: "11/3",
            2034: "28/2",
            2035: "18/2",
            2036: "7/2",
            2037: "27/1",
            2038: "16/1",
            2039: "5/1 26/12",
            2040: "15/12",
        },
    )


def test_india() -> None:
    c = India()
    _check_holiday_list(
        c,
        _d(1, 1, 2026),
        _d(31, 12, 2026),
        {
            2026: (
                "15/1 26/1 19/2 3/3 19/3 26/3 31/3 1/4 3/4 14/4 1/5 28/5 26/6 26/8 14/9 2/10 20/10 10/11 "
                "24/11 25/12"
            ),
        },
    )
    _check_holidays(
        c,
        {
            2005: "21/1",
            2006: "11/1",
            2007: "1/1",
            2008: "6/3",
            2009: "8/1",
            2010: "1/1",
            2011: "2/3",
            2012: "20/2",
            2013: "27/3",
            2014: "27/2",
            2019: "19/2",
            2020: "19/2",
            2021: "19/2",
            2022: "1/3",
            2023: "7/3",
            2024: "22/1",
            2025: "19/2",
        },
    )
