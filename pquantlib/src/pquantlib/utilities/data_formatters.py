"""Formatting of values for messages.

# C++ parity: ql/utilities/dataformatters.{hpp,cpp}, and the dates of ql/time/date.cpp.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pquantlib.time.date import Date


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, ... As in C++ only 11, 12 and 13 are special, so that 111 gives 111st.

    # C++ parity: ``io::ordinal``.
    """
    if n in (11, 12, 13):
        return f"{n}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def rate(x: float) -> str:
    """4.250000 %

    # C++ parity: ``io::rate``.
    """
    return f"{100.0 * x:.6f} %"


def sequence(values: Iterable[float]) -> str:
    """( 1 0.25 )

    # C++ parity: ``io::sequence``.
    """
    return "".join(["( ", *(f"{x:g} " for x in values), ")"])


def iso_date(d: Date) -> str:
    """2026-07-16

    # C++ parity: ``io::iso_date``.
    """
    if d.serial == 0:
        return "null date"
    return f"{d.year()}-{int(d.month()):02d}-{d.day_of_month():02d}"


__all__ = ["iso_date", "ordinal", "rate", "sequence"]
