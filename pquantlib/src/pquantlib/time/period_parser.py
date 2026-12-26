"""Period string parsing.

# C++ parity: ql/utilities/dataparsers.{hpp,cpp} ``class PeriodParser`` (v1.44.1).

The C++ static class is flattened to a module of free functions. As in C++:

1. The text is split after each of the letters ``DdWwMmYy``.
2. Each part is ``<signed_int><unit_letter>``. What stands before the number,
   or between it and the letter, is ignored: ``1.5M`` is one month.
3. The parts are summed via ``Period`` addition — composite tokens like ``1Y6M``
   work because ``Period(1, Years) + Period(6, Months) == Period(18, Months)``.
"""

from __future__ import annotations

import re
from typing import Final

from pquantlib import qassert
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_UNITS: Final[dict[str, TimeUnit]] = {
    "D": TimeUnit.Days,
    "W": TimeUnit.Weeks,
    "M": TimeUnit.Months,
    "Y": TimeUnit.Years,
}
_UNIT_LETTER: Final[re.Pattern[str]] = re.compile("[DdWwMmYy]")
_NUMBER_START: Final[re.Pattern[str]] = re.compile("[-+0-9]")
_NUMBER: Final[re.Pattern[str]] = re.compile("[ \\t\\n\\v\\f\\r]*([-+]?[0-9]+)")
_MAX_INTEGER: Final[int] = 2**31 - 1


def stoi(text: str) -> int:
    """The number at the start of a text, which may stand behind blanks and before anything else.

    # C++ parity: ``std::stoi``, which the parsers of periods and dates use. A ``ValueError`` stands for its
    # ``std::invalid_argument`` and ``std::out_of_range``, which are no errors of the library either.
    """
    number = _NUMBER.match(text)
    if number is None:
        raise ValueError("stoi: no conversion")
    n = int(number.group(1))
    if not -_MAX_INTEGER - 1 <= n <= _MAX_INTEGER:
        raise ValueError("stoi: out of range")
    return n


def _parse_one_period(token: str) -> Period:
    """The period of a text whose last character is its only unit letter."""
    qassert.require(len(token) > 1, "single period require a string of at least 2 characters")
    units = _UNITS[token[-1].upper()]
    start = _NUMBER_START.search(token)
    if start is None:
        qassert.fail(f"no numbers of {units.name} provided")
    try:
        n = stoi(token[start.start() :])
    except ValueError as e:
        qassert.fail(f"unable to parse the number of units of {units.name} in '{token}'. Error:{e}")
    return Period(n, units)


def parse(s: str) -> Period:
    """Parse a period string like ``"3M"``, ``"1Y6M"``, ``"-2W"``, ``"+5D"``."""
    size = len(s.encode())
    qassert.require(size > 1, "period string length must be at least 2")
    qassert.require(size <= 50, "period string length can be at most 50")

    parts: list[str] = []
    rest = s
    while rest:
        letter = _UNIT_LETTER.search(rest)
        if letter is None:
            qassert.fail(f"no units found while parsing{rest}")
        parts.append(rest[: letter.end()])
        rest = rest[letter.end() :]
        qassert.require(len(parts) < size, f"unknown '{s}' unit")

    result = _parse_one_period(parts[0])
    for part in parts[1:]:
        result = result + _parse_one_period(part)
    return result
