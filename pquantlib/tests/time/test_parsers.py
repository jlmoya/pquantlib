"""Cross-validate parsers against the C++ probe.

Probe source: migration-harness/cpp/probes/time/parsers_probe.cpp
Reference:    migration-harness/references/time/parsers.json

Formatted dates have a separate probe and reader in test_formatted_dates.py.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.testing import reference_reader
from pquantlib.time import date_parser, period_parser
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("time/parsers")


# --- PeriodParser.parse -----------------------------------------------------


def test_period_parse_matches_cpp(cpp: dict[str, Any]) -> None:
    for case in cpp["period_parse"]:
        p = period_parser.parse(str(case["input"]))
        assert p.length == int(case["length"]), case
        assert p.units.name == case["units"], case


def test_period_parse_odd_texts_match_cpp(cpp: dict[str, Any]) -> None:
    for case in cpp["period_parse_odd"]:
        if "message" in case:
            with pytest.raises(LibraryException) as error:
                period_parser.parse(case["input"])
            # C++ adds what std::stoi says: "stoi" on Linux, "stoi: no conversion" or "stoi: out of range" on macOS and here
            text = (
                re.sub("(Error:stoi): .*", r"\1", str(error.value))
                if case["message"].endswith("Error:stoi")
                else str(error.value)
            )
            assert text == case["message"]
        else:
            p = period_parser.parse(case["input"])
            assert (p.length, p.units.name) == (case["length"], case["units"]), case


# --- DateParser.parse_iso ---------------------------------------------------


def test_date_parse_iso_matches_cpp(cpp: dict[str, Any]) -> None:
    for case in cpp["date_parse_iso"]:
        d = date_parser.parse_iso(str(case["input"]))
        assert d.serial == int(case["serial"]), case
        assert d.year() == int(case["y"]), case
        assert int(d.month()) == int(case["m"]), case
        assert d.day_of_month() == int(case["d"]), case


def test_date_parse_iso_odd_texts_match_cpp(cpp: dict[str, Any]) -> None:
    """The constructor of a date refuses a year, a month or a day; a text without a number is no matter of the library."""
    for case in cpp["date_parse_iso_odd"]:
        if "message" in case:
            with pytest.raises(LibraryException) as error:
                date_parser.parse_iso(case["input"])
            assert str(error.value) == case["message"], case
        elif "invalid_argument" in case:
            with pytest.raises(ValueError, match=r"^stoi: no conversion$"):
                date_parser.parse_iso(case["input"])
        else:
            assert date_parser.parse_iso(case["input"]).serial == case["serial"], case


# --- DateParser.parse_formatted -------------------


def test_date_parse_formatted_iso() -> None:
    d = date_parser.parse_formatted("2024-03-15", "%Y-%m-%d")
    assert d == Date.from_ymd(15, Month.March, 2024)


def test_date_parse_formatted_us_style() -> None:
    d = date_parser.parse_formatted("03/15/2024", "%m/%d/%Y")
    assert d == Date.from_ymd(15, Month.March, 2024)


def test_date_parse_formatted_european_style() -> None:
    d = date_parser.parse_formatted("15.03.2024", "%d.%m.%Y")
    assert d == Date.from_ymd(15, Month.March, 2024)


def test_date_parse_formatted_invalid_raises() -> None:
    with pytest.raises(LibraryException, match="unable to parse"):
        date_parser.parse_formatted("not-a-date", "%Y-%m-%d")


# --- Round-trip sanity ------------------------------------------------------


def test_period_parse_round_trip_via_period_arithmetic() -> None:
    # parser → Period arithmetic agreement
    p = period_parser.parse("1Y6M")
    assert p.length == 18
    assert p.units == TimeUnit.Months
    # via direct addition
    assert p == Period(1, TimeUnit.Years) + Period(6, TimeUnit.Months)


def test_iso_uses_utf8_byte_offsets() -> None:
    with pytest.raises(LibraryException, match=r"^invalid format$"):
        date_parser.parse_iso("2025-1é-01")
    # The dashes are at byte offsets 4 and 7, but the month has no numeric prefix.
    with pytest.raises(ValueError, match=r"^stoi: no conversion$"):
        date_parser.parse_iso("2025-é-01")


def test_period_uses_utf8_byte_limits() -> None:
    assert period_parser.parse(" " * 46 + "é1D") == Period(1, TimeUnit.Days)
    with pytest.raises(LibraryException, match=r"^period string length can be at most 50$"):
        period_parser.parse(" " * 47 + "é1D")
    with pytest.raises(LibraryException, match=r"^no units found while parsingé$"):
        period_parser.parse("é")
