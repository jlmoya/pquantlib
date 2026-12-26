"""ZeroSpreadedTermStructure — base curve + Quote-driven spread on zero rate.

# C++ parity: ql/termstructures/yield/zerospreadedtermstructure.hpp (v1.44.1)

Adds the spread to the zero rate of the original curve under the
specified ``compounding`` / ``frequency``. The spreaded rate is then
re-expressed in continuous compounding before being returned, mirroring
the C++ ``equivalentRate(Continuous, NoFrequency, t)`` line.

``day_counter`` is an argument of a deprecated constructor of C++ and is not
used: the curve has the day counter of the original one.
"""

from __future__ import annotations

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.interest_rate import InterestRate
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.yield_.derived_term_structure import RelativeDerivedYieldTermStructure
from pquantlib.termstructures.yield_.zero_yield_structure import ZeroYieldStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.compounding import Compounding
from pquantlib.time.frequency import Frequency


class ZeroSpreadedTermStructure(RelativeDerivedYieldTermStructure, ZeroYieldStructure):
    """Adds a Quote-driven spread to a base curve's zero rate."""

    def __init__(
        self,
        original_curve: YieldTermStructure,
        spread: Quote,
        compounding: Compounding = Compounding.Continuous,
        frequency: Frequency = Frequency.NoFrequency,
        day_counter: DayCounter | None = None,
    ) -> None:
        del day_counter
        super().__init__(original_curve)
        self._spread: Quote = spread
        self._comp: Compounding = compounding
        self._freq: Frequency = frequency
        spread.register_with(self)

    # ---- ZeroYieldStructure implementation ---------------------------------

    def _zero_yield_impl(self, t: float) -> float:
        # C++ parity: ``zeroYieldImpl`` lines 90-97.
        zero_ir = self._original.zero_rate(t, self._comp, self._freq, extrapolate=True)
        spreaded = InterestRate(
            zero_ir.rate() + self._spread.value(),
            zero_ir.day_counter(),
            zero_ir.compounding(),
            zero_ir.frequency(),
        )
        return spreaded.equivalent_rate(Compounding.Continuous, Frequency.NoFrequency, t).rate()
