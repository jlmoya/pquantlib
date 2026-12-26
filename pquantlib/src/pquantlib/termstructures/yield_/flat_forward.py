"""FlatForward — constant-rate yield term structure.

# C++ parity: ql/termstructures/yield/flatforward.hpp +
#             ql/termstructures/yield/flatforward.cpp (v1.44.1)

C++ defines four constructors (date+Quote / date+rate / settlement+Quote
/ settlement+rate). ``__init__`` stands for all: it takes a Quote or a
rate, and either a reference date or ``settlement_days`` with a
``calendar``, and the curve then follows the evaluation date.

The class subclasses ``YieldTermStructure`` AND ``LazyObject`` to mirror
the C++ double-inheritance — recomputation of the ``InterestRate``
happens lazily on first ``discount`` call after construction or after
an observer-notified ``update``.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendar import Calendar
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency


class FlatForward(YieldTermStructure, LazyObject):
    """Flat (constant) interest-rate curve."""

    def __init__(
        self,
        reference_date: Date | None,
        forward: Quote | float,
        day_counter: DayCounter,
        compounding: Compounding = Compounding.Continuous,
        frequency: Frequency = Frequency.Annual,
        *,
        settlement_days: int | None = None,
        calendar: Calendar | None = None,
    ) -> None:
        """A constant rate from a date, or from a number of settlement days after the evaluation date.

        # C++ parity: FlatForward(date, Handle<Quote>, dc, comp, freq),
        # FlatForward(settlementDays, calendar, Handle<Quote>, dc, comp, freq)
        # and the two with a Rate in place of the Handle<Quote>.
        """
        qassert.require(
            (reference_date is None) != (settlement_days is None),
            "give exactly one of reference_date or settlement_days",
        )
        try:
            YieldTermStructure.__init__(
                self,
                reference_date=reference_date,
                calendar=calendar,
                day_counter=day_counter,
                settlement_days=settlement_days,
            )
        except Exception:
            # The traceback can keep a failed moving curve alive after its
            # calendar rejects the first reference date (observable.hpp:232-235).
            if settlement_days is not None:
                ObservableSettings().unregister_with(self)
            raise
        LazyObject.__init__(self)
        self._forward: Quote = forward if isinstance(forward, Quote) else SimpleQuote(forward)
        self._compounding: Compounding = compounding
        self._frequency: Frequency = frequency
        # Lazy: ``_rate`` is set in ``_perform_calculations``.
        self._rate: InterestRate | None = None
        self._forward.register_with(self)

    @classmethod
    def from_rate(
        cls,
        reference_date: Date | None,
        forward_rate: float,
        day_counter: DayCounter,
        compounding: Compounding = Compounding.Continuous,
        frequency: Frequency = Frequency.Annual,
        *,
        settlement_days: int | None = None,
        calendar: Calendar | None = None,
    ) -> FlatForward:
        """The same with a plain rate.

        # C++ parity: FlatForward(date, Rate, dc, comp, freq) and
        # FlatForward(settlementDays, calendar, Rate, dc, comp, freq).
        """
        return cls(
            reference_date,
            forward_rate,
            day_counter,
            compounding,
            frequency,
            settlement_days=settlement_days,
            calendar=calendar,
        )

    # ---- inspectors --------------------------------------------------------

    def compounding(self) -> Compounding:
        return self._compounding

    def compounding_frequency(self) -> Frequency:
        return self._frequency

    def max_date(self) -> Date:
        return Date.max_date()

    # ---- LazyObject + Observer wiring --------------------------------------

    def update(self) -> None:
        # C++ parity: FlatForward inline ``update`` — both LazyObject AND
        # YieldTermStructure parents need to be invalidated. We mirror
        # the call order: LazyObject (cache invalidation) then base.
        LazyObject.update(self)
        YieldTermStructure.update(self)

    def _perform_calculations(self) -> None:
        # C++ parity: ``performCalculations``: build the InterestRate from
        # the current quote value.
        self._rate = InterestRate(
            self._forward.value(), self.day_counter(), self._compounding, self._frequency
        )

    # ---- core discount calculation -----------------------------------------

    def _discount_impl(self, t: float) -> float:
        # C++ parity: inline ``discountImpl(Time)``: call ``calculate()``,
        # then defer to ``rate_.discountFactor(t)``.
        self.calculate()
        assert self._rate is not None
        return self._rate.discount_factor(t)
