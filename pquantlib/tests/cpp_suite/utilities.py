"""What the C++ test suite shares between its files.

# C++ parity: test-suite/utilities.hpp and utilities.cpp (v1.44.1). ``ExpectedErrorMessage`` is
``pytest.raises(LibraryException, match=re.escape(...))`` here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date


def flat_rate(forward: float | Quote, day_counter: DayCounter, today: Date | None = None) -> FlatForward:
    """``flatRate``; without ``today`` the curve moves with the evaluation date."""
    quote = forward if isinstance(forward, Quote) else SimpleQuote(forward)
    if today is None:
        return FlatForward(None, quote, day_counter, settlement_days=0, calendar=NullCalendar())
    return FlatForward(today, quote, day_counter)


def flat_vol(volatility: float | Quote, day_counter: DayCounter, today: Date | None = None) -> BlackConstantVol:
    """``flatVol``; without ``today`` the volatility moves with the evaluation date."""
    return BlackConstantVol(
        reference_date=today,
        settlement_days=0 if today is None else None,
        calendar=NullCalendar(),
        day_counter=day_counter,
        volatility=volatility,
    )


def relative_error(x1: float, x2: float, reference: float) -> float:
    """``relativeError``: absolute if the reference is zero, and negative if the reference is."""
    return abs(x1 - x2) / reference if reference != 0.0 else abs(x1 - x2)


def norm(values: Sequence[float], h: float) -> float:
    """``norm``: the square root of the trapezoidal integral of the squares."""
    squares = [v * v for v in values]
    return math.sqrt(h * (sum(squares) - 0.5 * squares[0] - 0.5 * squares[-1]))


def time_to_days(t: float, days_per_year: int = 360) -> int:
    """``timeToDays``: ``std::lround`` rounds halves away from zero."""
    return int(math.copysign(math.floor(abs(t * days_per_year) + 0.5), t))


class Flag:
    """An observer that remembers whether it was notified. Keep a reference to it: observers are held weakly."""

    def __init__(self) -> None:
        self._up = False

    def raise_(self) -> None:
        self._up = True

    def lower(self) -> None:
        self._up = False

    def is_up(self) -> bool:
        return self._up

    def update(self) -> None:
        self.raise_()
