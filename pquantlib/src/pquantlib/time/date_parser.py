"""Date string parsing.

# C++ parity: ql/utilities/dataparsers.hpp ``class DateParser`` (v1.44.1).

The C++ static class is flattened to a module of free functions:

- ``parse_iso(s)``: parses ``"YYYY-MM-DD"`` exactly as the C++ implementation:
  only the length and the two dashes are checked, the constructor of ``Date``
  refuses what is no date, and a part without a number is a ``ValueError``.
- ``parse_formatted(s, fmt)`` follows the Boost Gregorian date input facet.
  Python-only directives use ``datetime.strptime`` when reached.
"""

from __future__ import annotations

import os
import re
from datetime import date, datetime
from functools import lru_cache
from struct import calcsize
from typing import cast

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period_parser import stoi
from pquantlib.time.weekday import Weekday


def parse_iso(s: str) -> Date:
    """Parse ``YYYY-MM-DD`` (10 bytes, dashes at offsets 4 and 7)."""
    if not s.isascii():
        # One character per UTF-8 byte keeps std::string offsets and ASCII numeric prefixes.
        s = s.encode().decode("latin1")
    qassert.require(
        len(s) == 10 and s[4] == "-" and s[7] == "-",
        "invalid format",
    )
    year, month, day = stoi(s[0:4]), stoi(s[5:7]), stoi(s[8:10])
    return Date.from_ymd(day, cast("Month", month), year)


# Boost 1.92 date_facet.hpp:458-465 uses the classic locale, regardless of LC_TIME.
_MONTHS = tuple(m.name.lower().encode() for m in Month)
_WEEKDAYS = tuple(w.name.lower().encode() for w in Weekday)
_NAMES = {
    "a": tuple(w[:3] for w in _WEEKDAYS),
    "A": _WEEKDAYS,
    "b": tuple(m[:3] for m in _MONTHS),
    "B": _MONTHS,
}
_WIDTH = {"Y": 4, "y": 2, "m": 2, "d": 2, "e": 2, "j": 3}
# Week dates, time of day, zones, and locale-specific representations.
_PYTHON_FIELDS = frozenset("GUWuwVHIklMSfpPTrRzZOcxX")
_EPOCH = date(1901, 1, 1).toordinal()

# Boost 1.92 date_duration.hpp:134-138 uses int_adapter<long>.
_LONG_BITS = 8 * calcsize("l")


def _serial_bits() -> int:
    """QuantLib v1.44.1 time/date.hpp:128 uses int_fast32_t, 32 bits on Darwin."""
    try:
        libc = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, OSError, ValueError):
        return 32
    return _LONG_BITS if libc and libc.startswith("glibc ") else 32


_SERIAL_BITS = _serial_bits()


def _special_days(days: int) -> int:
    """Effective offset after conversion and addition in Date::operator+."""
    # date.hpp:408-410 adds the offset to serial 367. For LONG_MAX and
    # LONG_MAX-1 on glibc this overflows signed long (undefined in C++).
    # Model the pinned build's two's-complement result, including narrowing.
    first = Date.min_date().serial
    sign = 1 << (_SERIAL_BITS - 1)
    serial = (first + days + sign) % (2 * sign) - sign
    return serial - first


# Boost int_adapter.hpp:56-67. Failed extraction leaves not-a-date-time.
_LONG_MAX = (1 << (_LONG_BITS - 1)) - 1
_NOT_A_DATE = _special_days(_LONG_MAX - 1)
_SPECIAL = {
    b"not-a-date-time": _NOT_A_DATE,
    b"+infinity": _special_days(_LONG_MAX),
    b"-infinity": _special_days(-_LONG_MAX - 1),
    b"minimum-date-time": date(1400, 1, 1).toordinal() - _EPOCH,
    b"maximum-date-time": date.max.toordinal() - _EPOCH,
}


@lru_cache
def _fields(fmt: str, *, extensions: bool = True) -> tuple[tuple[str, ...], bool]:
    """Each literal byte and %% consumes one byte without comparing it."""
    fields: list[str] = []
    # A conversion consumes just the first byte after %, even for multibyte text.
    chars = map(chr, fmt.encode())
    for char in chars:
        if char != "%":
            fields.append("%")
            continue
        field = next(chars, "")
        if field in _WIDTH or field in _NAMES or field == "%":
            fields.append(field)
        elif extensions and field in _PYTHON_FIELDS:
            return (*fields, field), True
        # The facet ignores unrecognized conversions and a final bare %.
    return tuple(fields), False


def _special_value(text: bytes, pos: int) -> tuple[int | None, int]:
    """Boost consumes a matching prefix even if the special value is incomplete."""
    end = pos
    for special, offset in _SPECIAL.items():
        if text.startswith(special, pos):
            return offset, pos + len(special)
        for i, byte in enumerate(special, pos):
            if i == len(text) or text[i] != byte:
                break
            end = max(end, i + 1)
    return None, end


def _boost_days(text: bytes, fields: tuple[str, ...]) -> int | None:
    """Boost 1.92 format_date_parser.hpp:249-450, relative to 1901-01-01."""
    if not text:
        return _NOT_A_DATE
    year, month, day, ordinal = 1400, 1, 1, 0
    pos = 0
    for field in fields:
        if pos == len(text):
            break
        if field == "%":
            pos += 1
            continue
        if field in _NAMES:
            for index, name in enumerate(_NAMES[field], 1):
                if text.startswith(name, pos):
                    if field in "bB":
                        month = index
                    pos += len(name)
                    break
            else:
                offset, _ = _special_value(text, pos)
                return _NOT_A_DATE if offset is None else offset
            continue

        width = _WIDTH.get(field)
        if width is None:
            # There is input for a Python-only conversion. Keep its validation error.
            return None
        digits = text[pos : pos + width]
        if field == "e":
            digits = digits.replace(b" ", b"0")
        if len(digits) == width and digits.isdigit():
            value = int(digits)
            pos += width
        else:
            # fixed_string_to_int returns -1 on short input. Only %y turns
            # that into a valid field by adding 2000 (lines 408-418).
            offset, pos = _special_value(text, pos)
            if offset is not None:
                return offset
            if field != "y":
                return _NOT_A_DATE
            if digits[:1].isdigit():
                pos += 1
            value = -1

        if field == "y":
            year = 2000 + value
        elif field == "Y" and value >= 1400:
            year = value
        elif field == "m" and 1 <= value <= 12:
            month = value
        elif field in "de" and 1 <= value <= 31:
            day = value
        elif field == "j" and 1 <= value <= 366:
            ordinal = value
        else:
            return _NOT_A_DATE

    if ordinal:
        # Boost counts from December 31 of the previous year, even for day 366.
        if year == 1400:
            return _NOT_A_DATE
        return date(year - 1, 12, 31).toordinal() + ordinal - _EPOCH
    try:
        return date(year, month, day).toordinal() - _EPOCH
    except ValueError:
        return _NOT_A_DATE


def parse_formatted(s: str, fmt: str) -> Date:
    """Parse a date as in QuantLib v1.44.1 ql/utilities/dataparsers.cpp:92-102.

    Numeric fields are fixed width. %y means 2000-2099, %e uses space
    padding and %j overrides month and day. A malformed %y can yield
    1999 when Boost reads -1. English weekday names are
    consumed without verifying the weekday. Parsing stops when either
    the input or the format ends. Python week, time and locale directives
    select strptime for the entire format. If that fails, a Gregorian
    date can still finish before the first such directive.
    """
    fields, extended = _fields(fmt)
    extension_error = None
    if extended:
        try:
            dt = datetime.strptime(s, fmt)
        except re.PatternError:
            # Locale directives such as %x can repeat a named group from the date.
            # No strptime format exists in that case. Boost ignores unknown directives.
            fields, _ = _fields(fmt, extensions=False)
        except ValueError as exc:
            extension_error = exc
        else:
            return Date.from_ymd(dt.day, Month(dt.month), dt.year)

    days = _boost_days(s.encode().lstrip().lower(), fields)
    if days is None:
        qassert.fail(f"unable to parse '{s}' with format '{fmt}': {extension_error}")
    try:
        return Date.min_date() + days
    except LibraryException as exc:
        # Keep the exact QuantLib range error and attach the failing input separately.
        exc.add_note(f"unable to parse '{s}' with format '{fmt}'")
        raise
