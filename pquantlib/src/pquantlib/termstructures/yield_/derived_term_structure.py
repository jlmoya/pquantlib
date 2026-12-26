"""Base classes for the yield curves that are built on another one.

# C++ parity: ql/termstructures/yield/derivedtermstructure.hpp (v1.44.1)

C++ templates both classes on the kind of curve they are, ``YieldTermStructure`` or ``ZeroYieldStructure``. Here
that class is named after them in the list of bases::

    class ForwardSpreadedTermStructure(RelativeDerivedYieldTermStructure, ZeroYieldStructure): ...
"""

from __future__ import annotations

from typing import Any

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date


class DerivedYieldTermStructure(YieldTermStructure):
    """A curve that has its own reference date, and takes day counter, end and extrapolation from another one.

    It extrapolates if the original curve does: that is looked up when it is built, and again at every notification,
    which also undoes an ``enable_extrapolation`` of the curve itself. Telling the original curve to extrapolate
    does not notify.
    """

    def __init__(self, original_curve: YieldTermStructure, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._original: YieldTermStructure = original_curve
        original_curve.register_with(self)
        self._setup_extrapolation()

    def day_counter(self) -> DayCounter:
        return self._original.day_counter()

    def max_date(self) -> Date:
        return self._original.max_date()

    def update(self) -> None:
        self._setup_extrapolation()
        super().update()

    def _setup_extrapolation(self) -> None:
        if linked(self._original) is not None:
            self.enable_extrapolation(self._original.allows_extrapolation())


class RelativeDerivedYieldTermStructure(DerivedYieldTermStructure):
    """A derived curve that also starts where the original one does."""

    def __init__(self, original_curve: YieldTermStructure) -> None:
        super().__init__(original_curve)

    def reference_date(self) -> Date:
        return self._original.reference_date()

    def calendar(self) -> Calendar:
        return self._original.calendar()

    def settlement_days(self) -> int:
        return self._original.settlement_days()


__all__ = ["DerivedYieldTermStructure", "RelativeDerivedYieldTermStructure"]
