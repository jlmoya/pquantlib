"""A curve that stands for another one, which may come later or be exchanged.

# C++ parity: ``RelinkableHandle<YieldTermStructure>`` (ql/handle.hpp, v1.44.1).

The port has no handles: what needs a curve takes the curve itself. Where C++ code relinks a handle after it was given
away, give a :class:`RelinkableYieldTermStructure` instead of the curve. Everything that it is asked is asked of the
curve that it is linked to. While there is none it is empty, which is the same as no curve for the classes that can do
without one.
"""

from __future__ import annotations

from typing import final

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.patterns.observer import observe, stop_observing
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date


@final
class RelinkableYieldTermStructure(YieldTermStructure):
    """Forwards to the curve that it is linked to, and tells its observers when that is another one.

    With ``register_as_observer`` its observers also hear of the changes of the linked curve. A link in a cycle of
    curves does without, because its notifications would go round.
    """

    def __init__(self, curve: YieldTermStructure | None = None, register_as_observer: bool = True) -> None:
        super().__init__()
        self._link: YieldTermStructure | None = None
        self._is_observer: bool = False
        self.link_to(curve, register_as_observer)

    # ---- the link ----------------------------------------------------------

    def link_to(self, curve: YieldTermStructure | None, register_as_observer: bool = True) -> None:
        if curve is self._link and register_as_observer == self._is_observer:
            return
        if self._is_observer:
            stop_observing(self, self._link)
        self._link = curve
        self._is_observer = register_as_observer
        if register_as_observer:
            observe(self, curve)
        self.notify_observers()

    def reset(self) -> None:
        """Link to no curve."""
        self.link_to(None)

    def empty(self) -> bool:
        return self._link is None

    def current_link(self) -> YieldTermStructure:
        qassert.require(self._link is not None, "empty Handle cannot be dereferenced")
        assert self._link is not None
        return self._link

    def update(self) -> None:
        self.notify_observers()

    # ---- the linked curve --------------------------------------------------

    def day_counter(self) -> DayCounter:
        return self.current_link().day_counter()

    def calendar(self) -> Calendar:
        return self.current_link().calendar()

    def settlement_days(self) -> int:
        return self.current_link().settlement_days()

    def reference_date(self) -> Date:
        return self.current_link().reference_date()

    def time_from_reference(self, d: Date) -> float:
        return self.current_link().time_from_reference(d)

    def max_date(self) -> Date:
        return self.current_link().max_date()

    def max_time(self) -> float:
        return self.current_link().max_time()

    def enable_extrapolation(self, enabled: bool = True) -> None:
        self.current_link().enable_extrapolation(enabled)

    def disable_extrapolation(self, disabled: bool = True) -> None:
        self.current_link().disable_extrapolation(disabled)

    def allows_extrapolation(self) -> bool:
        return self.current_link().allows_extrapolation()

    def jump_dates(self) -> list[Date]:
        return self.current_link().jump_dates()

    def jump_times(self) -> list[float]:
        return self.current_link().jump_times()

    def discount(self, t: float | Date, extrapolate: bool = False) -> float:
        return self.current_link().discount(t, extrapolate)

    def _discount_impl(self, t: float) -> float:
        return self.current_link().discount(t, True)


def linked[Curve](curve: Curve) -> Curve | None:
    """The curve, or ``None`` if it is a link without a curve behind it.

    # C++ parity: ``Handle::empty``.
    """
    return None if isinstance(curve, RelinkableYieldTermStructure) and curve.empty() else curve


__all__ = ["RelinkableYieldTermStructure", "linked"]
