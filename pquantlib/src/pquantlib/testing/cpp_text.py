"""Messages of C++ QuantLib, in the form this port gives them."""

from __future__ import annotations

import re

from pquantlib.time.date import Date
from pquantlib.time.month import Month

_LONG_DATE = re.compile(r"([A-Z][a-z]+) (\d+)(?:st|nd|rd|th), (\d{4})")


def with_iso_dates(message: str) -> str:
    """``message`` with dates such as "May 2nd, 2024" written "2024-05-02"."""

    def iso(m: re.Match[str]) -> str:
        return str(Date.from_ymd(int(m[2]), Month[m[1]], int(m[3])))

    return _LONG_DATE.sub(iso, message)


__all__ = ["with_iso_dates"]
