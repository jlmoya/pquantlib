"""BlackConstantVol — constant Black volatility (no time or strike dependence).

# C++ parity: ql/termstructures/volatility/equityfx/blackconstantvol.hpp (v1.42.1).

Two constructors:

- raw ``Volatility`` (float) — internally wrapped in a ``SimpleQuote``.
- ``Quote`` reference — registered as an observer so vol changes
  propagate through the term-structure graph.

``max_date`` is ``Date.max_date()`` (the curve never expires).
``min_strike`` / ``max_strike`` are ``-inf`` / ``+inf`` (the curve is
strike-independent).

C++ also has constructors that take ``settlementDays`` (mode 3); those
are deferred — the L2-E pilot ports only the fixed-reference-date mode.
"""

from __future__ import annotations

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import (
    BlackVolatilityTermStructure,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date


class BlackConstantVol(BlackVolatilityTermStructure):
    """Constant Black volatility term structure (no time / strike dependence)."""

    def __init__(
        self,
        *,
        reference_date: Date | None = None,
        settlement_days: int | None = None,
        calendar: Calendar,
        day_counter: DayCounter,
        volatility: float | Quote,
    ) -> None:
        """A constant volatility from a date, or from a number of settlement days after the evaluation date.

        # C++ parity: the constructors with ``const Date&`` and with ``Natural settlementDays``.
        """
        qassert.require(
            (reference_date is None) != (settlement_days is None),
            "give exactly one of reference_date or settlement_days",
        )
        super().__init__(
            business_day_convention=BusinessDayConvention.Following,
            reference_date=reference_date,
            settlement_days=settlement_days,
            calendar=calendar,
            day_counter=day_counter,
        )
        self._volatility: Quote = (
            volatility if isinstance(volatility, Quote) else SimpleQuote(float(volatility))
        )
        # Register so vol-quote changes notify our own observers.
        self._volatility.register_with(self)

    def max_date(self) -> Date:
        return Date.max_date()

    def min_strike(self) -> float:
        return -QL_MAX_REAL

    def max_strike(self) -> float:
        return QL_MAX_REAL

    def _black_vol_impl(self, t: float, strike: float) -> float:
        _ = t, strike  # constant in both
        return self._volatility.value()

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(BlackConstantVol, self, visitor):
            super().accept(visitor)

    def _black_variances_impl(self, t: float, strikes: Array) -> Array:
        return np.full(strikes.size, self._black_variance_impl(t, 0.0))
