"""Formatting of values for messages.

# C++ parity: ql/utilities/dataformatters.{hpp,cpp}, and the dates of ql/time/date.cpp.
"""

from __future__ import annotations

from pquantlib.time.date import Date


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, ...

    # C++ parity: ``io::ordinal``.
    """
    if n % 100 in (11, 12, 13):
        return f"{n}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def rate(x: float) -> str:
    """4.250000 %

    # C++ parity: ``io::rate``.
    """
    return f"{100.0 * x:.6f} %"


def long_date(d: Date) -> str:
    """July 16th, 2026, the way C++ prints a date by default.

    # C++ parity: ``io::long_date``.
    """
    return f"{d.month().name} {ordinal(d.day_of_month())}, {d.year()}"


__all__ = ["long_date", "ordinal", "rate"]
