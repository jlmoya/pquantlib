"""ForwardSpreadedTermStructure — base curve + constant additive spread.

# C++ parity: ql/termstructures/yield/forwardspreadedtermstructure.hpp (v1.44.1)

Despite the name, the C++ implementation adds the spread to the
*continuously-compounded zero rate* of the original curve. This is
algebraically equivalent to adding the spread to the instantaneous
forward when the spread is constant (since the integral relationship
``z(t) = (1/t) ∫ f(s) ds`` shifts uniformly).

The spread is Quote-driven so it can be bumped without rebuilding the
curve. Observability propagates through both the original curve and
the spread quote.
"""

from __future__ import annotations

from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.yield_.derived_term_structure import RelativeDerivedYieldTermStructure
from pquantlib.termstructures.yield_.zero_yield_structure import ZeroYieldStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.compounding import Compounding
from pquantlib.time.frequency import Frequency


class ForwardSpreadedTermStructure(RelativeDerivedYieldTermStructure, ZeroYieldStructure):
    """Adds a constant Quote-driven spread to a base curve's zero rate."""

    def __init__(self, original_curve: YieldTermStructure, spread: Quote) -> None:
        super().__init__(original_curve)
        self._spread: Quote = spread
        spread.register_with(self)

    # ---- ZeroYieldStructure implementation ---------------------------------

    def _zero_yield_impl(self, t: float) -> float:
        # C++ parity: ``zeroYieldImpl`` — z_orig(t, Continuous, NoFrequency)
        # + spread. Continuous + NoFrequency is the C++ default for this
        # bumped rate (NoFrequency makes sense for Continuous compounding).
        original_zero = self._original.zero_rate(
            t, Compounding.Continuous, Frequency.NoFrequency, extrapolate=True
        ).rate()
        return original_zero + self._spread.value()
