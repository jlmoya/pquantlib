"""LocalConstantVol — constant local volatility (no time or asset dependence).

# C++ parity: ql/termstructures/volatility/equityfx/localconstantvol.hpp.

Local vol and Black vol coincide when sigma is at most a function of
time (the integrated-variance equality reduces to a pointwise equality
under no S-dependence). This class is therefore essentially a proxy for
``BlackConstantVol`` from the local-vol side.

C++ supports both a raw ``Volatility`` constructor and a ``Handle<Quote>``
constructor; PQuantLib unifies these into a single keyword that accepts
either ``float`` or ``Quote``.
"""

from __future__ import annotations

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.local_vol_term_structure import (
    LocalVolTermStructure,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date


class LocalConstantVol(LocalVolTermStructure):
    """Constant local-vol term structure (no time / asset dependence)."""

    def __init__(
        self,
        *,
        reference_date: Date | None = None,
        settlement_days: int | None = None,
        calendar: Calendar | None = None,
        volatility: float | Quote,
        day_counter: DayCounter,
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
        self._volatility.register_with(self)

    def max_date(self) -> Date:
        return Date.max_date()

    def min_strike(self) -> float:
        return -QL_MAX_REAL

    def max_strike(self) -> float:
        return QL_MAX_REAL

    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        _ = t, underlying_level
        return self._volatility.value()

    def _local_vols_impl(self, t: float, underlying_levels: Array, illegal: float | None) -> Array:
        if type(self)._local_vol_impl is not LocalConstantVol._local_vol_impl:
            return super()._local_vols_impl(t, underlying_levels, illegal)
        try:
            vol = self._volatility.value()
        except LibraryException:
            if illegal is None:
                raise
            vol = illegal
        return np.full(underlying_levels.shape, vol, dtype=np.float64)

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(LocalConstantVol, self, visitor):
            super().accept(visitor)
