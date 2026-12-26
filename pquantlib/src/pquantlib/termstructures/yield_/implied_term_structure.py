"""ImpliedTermStructure — forward-shifted view of an existing curve.

# C++ parity: ql/termstructures/yield/impliedtermstructure.hpp (v1.44.1)

Given a base ``YieldTermStructure`` and a future reference date, this
class exposes a curve whose effective reference date is the future
one. Discount factors are computed by ratioing the base curve's
discount at the absolute time corresponding to a relative time ``t``
from the new reference date.

Day counter, last date and extrapolation are those of the base curve. The
calendar and the settlement days are its own: it only has them when it moves
with the evaluation date.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.termstructures.yield_.derived_term_structure import DerivedYieldTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date


class ImpliedTermStructure(DerivedYieldTermStructure):
    """Forward-shifted view of an existing yield curve."""

    def __init__(
        self,
        original_curve: YieldTermStructure,
        reference_date: Date | None = None,
        *,
        settlement_days: int | None = None,
        calendar: Calendar | None = None,
    ) -> None:
        """Give either the reference date, or the settlement days and their calendar.

        # C++ parity: the two constructors, impliedtermstructure.hpp:51-52.
        """
        qassert.require(
            (reference_date is None) != (settlement_days is None),
            "give exactly one of reference_date or settlement_days",
        )
        # The discount and the time of the reference date on the original curve, until something changes.
        self._ref_df: float | None = None
        self._ref_time: float = 0.0
        super().__init__(
            original_curve, reference_date=reference_date, settlement_days=settlement_days, calendar=calendar
        )

    def update(self) -> None:
        self._ref_df = None
        super().update()

    def _discount_impl(self, t: float) -> float:
        # t is relative to *this* curve's reference date; convert to the
        # original curve's time axis by adding the year-fraction between
        # the original's reference date and this curve's reference date.
        if self._ref_df is None:
            ref = self.reference_date()
            self._ref_time = self.day_counter().year_fraction(
                self._original.reference_date(), ref
            )
            self._ref_df = self._original.discount(ref, True)
        return self._original.discount(t + self._ref_time, True) / self._ref_df
