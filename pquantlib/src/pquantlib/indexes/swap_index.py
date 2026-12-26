"""SwapIndex — swap-rate index referencing an IborIndex.

QuantLib v1.44.1 swapindex.hpp:101-104 and swapindex.cpp:76-105 retain
the last vanilla swap for repeated requests with the same fixing date.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.currencies.currency import Currency
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.interest_rate_index import InterestRateIndex
from pquantlib.patterns.observer import observe
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period

if TYPE_CHECKING:
    from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
    from pquantlib.instruments.vanilla_swap import VanillaSwap


class SwapIndex(InterestRateIndex):
    """Swap-rate index: fixed-vs-IBOR par-swap quote."""

    def __init__(
        self,
        family_name: str,
        tenor: Period,
        fixing_days: int,
        currency: Currency,
        fixing_calendar: Calendar,
        fixed_leg_tenor: Period,
        fixed_leg_convention: BusinessDayConvention,
        fixed_leg_day_counter: DayCounter,
        ibor_index: IborIndex,
        discounting_term_structure: YieldTermStructureProtocol | None = None,
    ) -> None:
        super().__init__(
            family_name,
            tenor,
            fixing_days,
            currency,
            fixing_calendar,
            fixed_leg_day_counter,
        )
        self._fixed_leg_tenor: Period = fixed_leg_tenor
        self._fixed_leg_convention: BusinessDayConvention = fixed_leg_convention
        self._fixed_leg_day_counter: DayCounter = fixed_leg_day_counter
        self._ibor_index: IborIndex = ibor_index
        self._discount: YieldTermStructureProtocol | None = discounting_term_structure
        self._exogenous_discount: bool = discounting_term_structure is not None
        self._last_vanilla: tuple[Date, VanillaSwap] | None = None
        observe(self, ibor_index)
        observe(self, discounting_term_structure)

    # --- InterestRateIndex interface ------------------------------------------

    def maturity_date(self, value_date: Date) -> Date:
        """The maturity of the swap that starts on ``value_date``.

        # C++ parity: ``SwapIndex::maturityDate`` (swapindex.cpp:114-117).
        """
        return self.underlying_swap(self.fixing_date(value_date)).maturity_date()

    def forecast_fixing(self, fixing_date: Date) -> float:
        """Par-swap rate at ``fixing_date`` — drives the underlying vanilla swap.

        # C++ parity: ql/indexes/swapindex.cpp ``SwapIndex::forecastFixing``
        # calls ``underlyingSwap(fixingDate)->fairRate()``.
        """
        return self.underlying_swap(fixing_date).fair_rate()

    def underlying_swap(self, fixing_date: Date) -> FixedVsFloatingSwap:
        """The swap behind the fixing, with a fixed rate of zero.

        # C++ parity: ql/indexes/swapindex.cpp ``SwapIndex::underlyingSwap`` —
        # delegates to ``MakeVanillaSwap`` with effective date = value_date(fixing_date).

        The declared return type is the common ``FixedVsFloatingSwap`` base
        rather than ``VanillaSwap``: in C++ ``underlyingSwap`` is non-virtual,
        so ``OvernightIndexedSwapIndex`` *hides* it with an overload returning
        an ``OvernightIndexedSwap``. Python has no name hiding, so the base
        annotation has to admit both concrete swaps for the subclass to remain
        a well-typed override. This implementation still returns a
        ``VanillaSwap``.
        """
        qassert.require(fixing_date != Date(), "null fixing date")
        if self._last_vanilla is not None and self._last_vanilla[0] == fixing_date:
            return self._last_vanilla[1]

        # Local import to keep the layering clean — indexes/ depend only on
        # cashflows + termstructures; instruments/make_vanilla_swap pulls in
        # the L3 swap stack which would invert the dependency order on
        # module import.
        from pquantlib.instruments.make_vanilla_swap import make_vanilla_swap  # noqa: PLC0415

        swap = make_vanilla_swap(
            swap_tenor=self._tenor,
            ibor_index=self._ibor_index,
            fixed_rate=0.0,
            effective_date=self.value_date(fixing_date),
            fixed_leg_calendar=self._fixing_calendar,
            fixed_leg_tenor=self._fixed_leg_tenor,
            fixed_leg_convention=self._fixed_leg_convention,
            fixed_leg_termination_convention=self._fixed_leg_convention,
            fixed_leg_day_count=self._fixed_leg_day_counter,
            discount_curve=self._discount,
        )
        self._last_vanilla = (fixing_date, swap)
        return swap

    # --- inspectors ------------------------------------------------------------

    def fixed_leg_tenor(self) -> Period:
        return self._fixed_leg_tenor

    def fixed_leg_convention(self) -> BusinessDayConvention:
        return self._fixed_leg_convention

    def fixed_leg_day_counter(self) -> DayCounter:
        return self._fixed_leg_day_counter

    def ibor_index(self) -> IborIndex:
        return self._ibor_index

    def forwarding_term_structure(self) -> YieldTermStructureProtocol | None:
        return self._ibor_index.forecast_term_structure()

    def discounting_term_structure(self) -> YieldTermStructureProtocol | None:
        return self._discount

    def exogenous_discount(self) -> bool:
        return self._exogenous_discount

    # --- mutators --------------------------------------------------------------

    def clone(
        self,
        forwarding: YieldTermStructureProtocol | None = None,
        discounting: YieldTermStructureProtocol | None = None,
    ) -> SwapIndex:
        """Mirror C++ ``SwapIndex::clone`` (curve-overload variant)."""
        return SwapIndex(
            self._family_name,
            self._tenor,
            self._fixing_days,
            self._currency,
            self._fixing_calendar,
            self._fixed_leg_tenor,
            self._fixed_leg_convention,
            self._fixed_leg_day_counter,
            self._ibor_index.clone(forwarding) if forwarding is not None else self._ibor_index,
            discounting if discounting is not None else self._discount,
        )

    def clone_with_tenor(self, tenor: Period) -> SwapIndex:
        """Same index at a different swap tenor.

        # C++ parity: the ``SwapIndex::clone(const Period&)`` overload
        # (swapindex.cpp:154-178). Python has no overloading, so the tenor
        # variant gets its own name; everything else is carried across
        # unchanged, and the discount curve only when it was exogenous —
        # otherwise the clone would acquire an exogenous discount curve the
        # original did not have.
        """
        return SwapIndex(
            self._family_name,
            tenor,
            self._fixing_days,
            self._currency,
            self._fixing_calendar,
            self._fixed_leg_tenor,
            self._fixed_leg_convention,
            self._fixed_leg_day_counter,
            self._ibor_index,
            self._discount if self._exogenous_discount else None,
        )
