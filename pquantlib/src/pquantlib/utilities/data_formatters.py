"""Formatting of values for messages.

# C++ parity: ql/utilities/dataformatters.{hpp,cpp}.
"""

from __future__ import annotations


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, ...

    # C++ parity: ``io::ordinal``.
    """
    if n % 100 in (11, 12, 13):
        return f"{n}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


__all__ = ["ordinal"]
