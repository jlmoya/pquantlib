"""Callability + CallabilitySchedule — call/put schedule for callable bonds.

# C++ parity: ql/instruments/callabilityschedule.hpp (v1.42.1).

Holds price, type and date of each call or put.
"""

from __future__ import annotations

from enum import IntEnum

from pquantlib.event import Event
from pquantlib.instruments.bond import BondPrice
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.time.date import Date


class CallabilityType(IntEnum):
    """C++ parity: ``Callability::Type`` enum (callabilityschedule.hpp:42)."""

    Call = 0
    Put = 1


class Callability(Event):
    """A single call/put right at a fixed price and date.

    # C++ parity: ``class Callability : public Event``.
    """

    def __init__(self, price: BondPrice, callability_type: CallabilityType, date: Date) -> None:
        super().__init__()
        self._price: BondPrice = price
        self._type: CallabilityType = callability_type
        self._date: Date = date

    def price(self) -> BondPrice:
        return self._price

    def type(self) -> CallabilityType:
        return self._type

    def date(self) -> Date:
        return self._date

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(Callability, self, visitor):
            super().accept(visitor)


# In the C++ source ``CallabilitySchedule`` is a ``typedef
# std::vector<ext::shared_ptr<Callability>>`` (callabilityschedule.hpp:73).
# Python's equivalent is a list — we export both a Python-idiomatic
# type alias and a concrete class (for ``isinstance`` checks).
CallabilitySchedule = list[Callability]


__all__ = ["Callability", "CallabilitySchedule", "CallabilityType"]
