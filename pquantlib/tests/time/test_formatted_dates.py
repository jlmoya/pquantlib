"""Exact serials and errors from java/time/formatted_dates_probe.cpp."""

from __future__ import annotations

import sys
from datetime import datetime

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.testing.reference_reader import load, load_every_system
from pquantlib.time.date_parser import parse_formatted

_KEY = "java/time/formatted/dates"
_CASES = load(_KEY)["cases"]


def test_native_formatted_date_reference() -> None:
    # The reader falls back to the macOS file if the Linux reference is missing.
    mac, linux = load_every_system(_KEY)
    assert len(mac["cases"]) == 233
    assert [c["inputs"] for c in mac["cases"]] == [c["inputs"] for c in linux["cases"]]
    assert linux["cases"] != mac["cases"]
    native = linux if sys.platform == "linux" else mac
    assert native["cases"] == _CASES


def test_probe_covers_every_two_digit_year() -> None:
    inputs = {(c["inputs"]["input"], c["inputs"]["format"]) for c in _CASES}
    assert len(inputs) == len(_CASES)
    assert {(f"{year:02}-12-31", "%y-%m-%d") for year in range(100)} <= inputs


@pytest.mark.parametrize(
    ("text", "fmt", "expected"),
    [pytest.param(c["inputs"]["input"], c["inputs"]["format"], c["expected"], id=c["name"]) for c in _CASES],
)
def test_formatted_dates_match_cpp(text: str, fmt: str, expected: int | str) -> None:
    if isinstance(expected, int):
        assert parse_formatted(text, fmt).serial == expected
    else:
        with pytest.raises(LibraryException) as error:
            parse_formatted(text, fmt)
        assert str(error.value) == expected


@pytest.mark.parametrize(
    ("text", "fmt"),
    [
        ("2015-W38-3", "%G-W%V-%u"),
        ("2015 37 3", "%Y %U %w"),
        ("2015-09-16T23:59:01.123+0000", "%Y-%m-%dT%H:%M:%S.%f%z"),
    ],
)
def test_python_extensions(text: str, fmt: str) -> None:
    expected = datetime.strptime(text, fmt)
    parsed = parse_formatted(text, fmt)
    assert parsed.serial == next(c["expected"] for c in _CASES if c["name"] == "2015-09-16")
    assert (parsed.year(), parsed.month(), parsed.day_of_month()) == (
        expected.year,
        expected.month,
        expected.day,
    )


def test_invalid_python_time_raises() -> None:
    with pytest.raises(LibraryException, match="unable to parse"):
        parse_formatted("2015-09-16 25:00", "%Y-%m-%d %H:%M")


@pytest.mark.parametrize(
    ("text", "serial"),
    [("2025", 45658), ("2025-01", 45658), ("2025-01-03", 45660), ("2025-01-03 ", 45660)],
)
def test_input_ends_before_time_directive(text: str, serial: int) -> None:
    assert parse_formatted(text, "%Y-%m-%d %H:%M").serial == serial


@pytest.mark.parametrize("text", ["-infinity", "+infinity", "not-a-date-time"])
def test_special_date_before_time_directive(text: str) -> None:
    # Boost returns the special value before reaching %H. Use the native serial conversion.
    expected = next(c["expected"] for c in _CASES if c["name"] == text)
    fmt = "%Y-%m-%d %H:%M"
    if isinstance(expected, int):
        assert parse_formatted(text, fmt).serial == expected
    else:
        with pytest.raises(LibraryException) as error:
            parse_formatted(text, fmt)
        assert str(error.value) == expected


@pytest.mark.parametrize("fmt", ["%Y-%m-%d %x", "%Y-%m-%d %c"])
@pytest.mark.parametrize("text", ["2025-01-03", "2025-01-03 Fri"])
def test_locale_directive_repeats_date_fields(text: str, fmt: str) -> None:
    assert parse_formatted(text, fmt).serial == 45660
