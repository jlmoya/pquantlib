"""Dates, and the codes of ECB, IMM and ASX dates.

# C++ parity: test-suite/dates.cpp (v1.44.1). ``todaysDate`` is in tests/time/test_date.py.
"""

from __future__ import annotations

from pquantlib.time.asx import ASX
from pquantlib.time.date import Date
from pquantlib.time.date_parser import parse_formatted, parse_iso
from pquantlib.time.ecb import ECB
from pquantlib.time.imm import IMM
from pquantlib.time.month import Month
from pquantlib.time.weekday import Weekday

from ._tools import APR, AUG, DEC, FEB, JAN, JUL, JUN, MAR, NOV, OCT, SEP, date

_CODES = [letter + digit for digit in "0123456789" for letter in "FGHJKMNQUVXZ"]


def test_ecb_is_ecb_code() -> None:
    assert ECB.is_ecb_code("JAN00")
    assert ECB.is_ecb_code("FEB78")
    assert ECB.is_ecb_code("mar58")
    assert ECB.is_ecb_code("aPr99")

    assert not ECB.is_ecb_code("")
    assert not ECB.is_ecb_code("JUNE99")
    assert not ECB.is_ecb_code("JUN1999")
    assert not ECB.is_ecb_code("JUNE")
    assert not ECB.is_ecb_code("JUNE1999")
    assert not ECB.is_ecb_code("1999")


def test_ecb_dates() -> None:
    known_dates = sorted(ECB.known_dates())
    assert known_dates

    assert len(ECB.next_dates(Date.min_date())) == len(known_dates)

    previous = Date.min_date()
    for current in known_dates:
        assert ECB.is_ecb_date(current), current
        day_before = current - 1
        assert not ECB.is_ecb_date(day_before), day_before
        assert ECB.next_date(day_before) == current
        assert ECB.next_date(previous) == current
        previous = current

    known_date = known_dates[0]
    ECB.remove_date(known_date)
    try:
        assert not ECB.is_ecb_date(known_date)
    finally:
        ECB.add_date(known_date)
    assert ECB.is_ecb_date(known_date)


def test_ecb_get_date_from_code() -> None:
    ref2000 = date(1, JAN, 2000)
    assert ECB.date("JAN05", ref2000) == date(19, JAN, 2005)
    assert ECB.date("FEB06", ref2000) == date(8, FEB, 2006)
    assert ECB.date("MAR07", ref2000) == date(14, MAR, 2007)
    assert ECB.date("APR08", ref2000) == date(16, APR, 2008)
    assert ECB.date("JUN09", ref2000) == date(10, JUN, 2009)
    assert ECB.date("JUL10") == date(14, JUL, 2010)
    assert ECB.date("AUG11") == date(10, AUG, 2011)
    assert ECB.date("SEP12") == date(12, SEP, 2012)
    assert ECB.date("OCT13") == date(9, OCT, 2013)
    assert ECB.date("NOV14") == date(12, NOV, 2014)
    assert ECB.date("DEC15") == date(9, DEC, 2015)


def test_ecb_get_code_from_date() -> None:
    assert ECB.code(date(18, JAN, 2006)) == "JAN06"
    assert ECB.code(date(10, MAR, 2010)) == "MAR10"
    assert ECB.code(date(1, NOV, 2017)) == "NOV17"


def test_ecb_next_code() -> None:
    assert ECB.next_code("JAN06") == "FEB06"
    assert ECB.next_code("FeB10") == "MAR10"
    assert ECB.next_code("OCT17") == "NOV17"
    assert ECB.next_code("dEC17") == "JAN18"
    assert ECB.next_code("dec99") == "JAN00"


def test_imm_dates() -> None:
    counter = date(1, JAN, 2000)
    last = date(1, JAN, 2040)
    while counter <= last:
        imm = IMM.next_date(counter, False)
        assert imm > counter
        assert IMM.is_imm_date(imm, False), f"{imm} is not an IMM date (calculated from {counter})"
        assert imm <= IMM.next_date(counter, True), f"{imm} is after the next one of the main cycle"
        # the date is the inverse of the code
        assert IMM.date(IMM.code(imm), counter) == imm
        # the codes refer to future dates; C++ looks at the first 40 of the 120 codes
        for code in _CODES[:40]:
            assert IMM.date(code, counter) >= counter, f"{code} at {counter}"
        counter = counter + 1


def test_asx_dates() -> None:
    counter = date(1, JAN, 2000)
    last = date(1, JAN, 2040)
    while counter <= last:
        asx = ASX.next_date(counter, False)
        assert asx > counter
        assert ASX.is_asx_date(asx, False), f"{asx} is not an ASX date (calculated from {counter})"
        assert asx <= ASX.next_date(counter, True), f"{asx} is after the next one of the main cycle"
        # the date is the inverse of the code
        assert ASX.date(ASX.code(asx), counter) == asx
        # the 120 codes refer to future dates
        for code in _CODES:
            assert ASX.date(code, counter) >= counter, f"{code} at {counter}"
        counter = counter + 1


def test_asx_dates_specific() -> None:
    # whether a date is an ASX date depends on the main cycle
    friday = date(12, JAN, 2024)
    assert friday.weekday() == Weekday.Friday
    assert ASX.is_asx_date(friday, False)
    assert not ASX.is_asx_date(friday, True)

    # the next date, from a code and a reference date
    assert ASX.next_date("F2", False, date(1, JAN, 2000)) == date(8, FEB, 2002)
    assert ASX.next_date("K3", True, date(1, JAN, 2014)) == date(9, JUN, 2023)

    # the next code
    assert ASX.next_code(date(1, JAN, 2024), False) == "F4"
    assert ASX.next_code(date(15, JAN, 2024), False) == "G4"
    assert ASX.next_code(date(15, JAN, 2024), True) == "H4"

    assert ASX.next_code("F4", False, date(1, JAN, 2020)) == "G4"
    assert ASX.next_code("Z4", True, date(1, JAN, 2020)) == "H5"


def test_consistency() -> None:
    month_lengths = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

    first = Date.min_date()
    day_of_year_old = first.day_of_year()
    day_old, month_old, year_old = first.day_of_month(), int(first.month()), first.year()
    weekday_old = int(first.weekday())

    for serial in range(first.serial_number() + 1, Date.max_date().serial_number() + 1):
        t = Date(serial)
        assert t.serial_number() == serial

        day_of_year = t.day_of_year()
        day, month, year = t.day_of_month(), int(t.month()), t.year()
        weekday = int(t.weekday())

        # no date is skipped
        assert day_of_year == day_of_year_old + 1 or (
            day_of_year == 1 and day_of_year_old == (366 if Date.is_leap(year_old) else 365)
        ), f"wrong day of year increment: {t}, {day_of_year} after {day_of_year_old}"
        day_of_year_old = day_of_year

        assert (day, month, year) in (
            (day_old + 1, month_old, year_old),
            (1, month_old + 1, year_old),
            (1, 1, year_old + 1),
        ), f"wrong day, month, year increment: {t} after {day_old}, {month_old}, {year_old}"
        day_old, month_old, year_old = day, month, year

        assert 1 <= month <= 12, f"invalid month: {t}"
        assert day >= 1, f"invalid day of month: {t}"
        assert day <= month_lengths[month - 1] or (month == 2 and day == 29 and Date.is_leap(year)), (
            f"invalid day of month: {t}"
        )

        assert weekday == weekday_old + 1 or (weekday == 1 and weekday_old == 7), f"invalid weekday: {t}"
        weekday_old = weekday

        # the same date from its day, month and year
        assert Date.from_ymd(day, Month(month), year).serial_number() == serial


def test_iso_dates() -> None:
    d = parse_iso("2006-01-15")
    assert d.day_of_month() == 15
    assert d.month() == JAN
    assert d.year() == 2006


def test_parse_dates() -> None:
    assert parse_formatted("2006-01-15", "%Y-%m-%d") == date(15, JAN, 2006)
    assert parse_formatted("12/02/2012", "%m/%d/%Y") == date(2, DEC, 2012)
    assert parse_formatted("12/02/2012", "%d/%m/%Y") == date(12, FEB, 2012)
    assert parse_formatted("20011002", "%Y%m%d") == date(2, OCT, 2001)


def test_can_hash() -> None:
    start = date(1, JAN, 2020)
    count = 500
    dates = [start + i for i in range(count)]
    others = [start + j for j in range(count)]
    hashes = [hash(d) for d in dates]
    other_hashes = [hash(d) for d in others]
    for lhs, lhs_hash in zip(dates, hashes, strict=True):
        for rhs, rhs_hash in zip(others, other_hashes, strict=True):
            assert (lhs == rhs) == (lhs_hash == rhs_hash), f"{lhs} and {rhs}"

    assert start in {date(1, JAN, 2020)}


def test_null_date() -> None:
    null_date = Date()
    assert null_date.serial_number() == 0
    hash(null_date)
