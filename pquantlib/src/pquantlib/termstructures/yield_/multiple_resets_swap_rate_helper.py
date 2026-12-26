"""MultipleResetsSwapRateHelper — bootstrap from multiple-resets swap quotes.

# C++ parity: ql/termstructures/yield/multipleresetsswaphelper.{hpp,cpp} (v1.44.1).

The quote is the fixed rate of a swap whose floating leg compounds or averages
``resets_per_coupon`` consecutive ibor fixings inside each accrual period
(:class:`~pquantlib.instruments.multiple_resets_swap.MultipleResetsSwap`).
``implied_quote`` is ``swap.fair_rate()``.

There is no ``Pillar::Choice`` in this helper: the pillar date is the latest
relevant date. That one is the last of the two final payments and of the end
of the last index fixing, which can be later than the end of the swap when the
last reset date was adjusted.

C++ links handles to the curve being bootstrapped; here the swap is built
again on that curve, as in ``SwapRateHelper``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.multiple_resets_coupon import MultipleResetsCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.patterns.observer import observe, unobserved
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.termstructures.bootstrap_helper import RelativeDateBootstrapHelper
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.frequency import Frequency

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.instruments.multiple_resets_swap import MultipleResetsSwap
    from pquantlib.quotes.quote import Quote
    from pquantlib.time.period import Period


class MultipleResetsSwapRateHelper(
    RelativeDateBootstrapHelper[YieldTermStructureProtocol]
):
    """Rate helper bootstrapping from multiple-resets swap quotes.

    # C++ parity: ``class MultipleResetsSwapRateHelper : public
    # RelativeDateRateHelper`` (multipleresetsswaphelper.hpp:36-73).
    """

    def __init__(
        self,
        settlement_days: int,
        tenor: Period,
        fixed_rate: Quote | float,
        ibor_index: IborIndex,
        resets_per_coupon: int,
        discounting_curve: YieldTermStructureProtocol | None = None,
        averaging_method: RateAveraging = RateAveraging.Compound,
        spread: float = 0.0,
        fixed_frequency: Frequency = Frequency.NoFrequency,
        fixed_day_count: DayCounter | None = None,
        fixed_convention: BusinessDayConvention = BusinessDayConvention.ModifiedFollowing,
    ) -> None:
        super().__init__(fixed_rate)
        self._settlement_days: int = settlement_days
        self._tenor: Period = tenor
        # On no curve: the curve under construction must not notify the helper.
        self._ibor_index: IborIndex = ibor_index.clone(None)
        self._resets_per_coupon: int = resets_per_coupon
        self._averaging_method: RateAveraging = averaging_method
        self._spread: float = spread
        self._fixed_frequency: Frequency = fixed_frequency
        # C++ parity: multipleresetsswaphelper.cpp:44 — an empty DayCounter
        # means "use the index's". ``None`` is this port's spelling of empty.
        self._fixed_day_count: DayCounter = (
            fixed_day_count if fixed_day_count is not None else ibor_index.day_counter()
        )
        self._fixed_convention: BusinessDayConvention = fixed_convention
        self._swap_discounting_curve: YieldTermStructureProtocol | None = None
        self._discount_curve: YieldTermStructureProtocol | None = discounting_curve
        self._swap: MultipleResetsSwap
        observe(self, self._ibor_index)
        observe(self, discounting_curve)
        self._initialize_dates_at_construction()

    # --- swap and dates ----------------------------------------------------

    def _discounting_curve(self) -> YieldTermStructureProtocol | None:
        """The curve given for discounting if there is one, else the curve being bootstrapped."""
        given = linked(self._discount_curve)
        return self._term_structure if given is None else given

    def _make_swap(self) -> MultipleResetsSwap:
        """The swap on the curve being bootstrapped, or on none before there is one.

        # C++ parity: first half of ``initializeDates`` (multipleresetsswaphelper.cpp:58-68).
        """
        # Local import: termstructures/ should not depend on instruments/ at
        # module-load time.
        from pquantlib.instruments.make_multiple_resets_swap import (  # noqa: PLC0415
            MakeMultipleResetsSwap,
        )
        from pquantlib.instruments.simplify_notification_graph import (  # noqa: PLC0415
            simplify_notification_graph,
        )

        curve = self._term_structure
        builder = (
            MakeMultipleResetsSwap(self._tenor, self._ibor_index.clone(curve), self._resets_per_coupon)
            .with_fixed_rate(0.0)
            .with_settlement_days(self._settlement_days)
            .with_fixed_leg_frequency(self._fixed_frequency)
            .with_fixed_leg_day_count(self._fixed_day_count)
            .with_fixed_leg_convention(self._fixed_convention)
            .with_floating_leg_spread(self._spread)
            .with_averaging_method(self._averaging_method)
        )
        self._swap_discounting_curve = discount = self._discounting_curve()
        if discount is not None:
            builder.with_discounting_term_structure(discount)
        swap = builder.build()
        simplify_notification_graph(swap, unregister_coupons=True)
        return swap

    def _initialize_dates(self) -> None:
        """# C++ parity: ``initializeDates`` (multipleresetsswaphelper.cpp:58-86)."""
        with unobserved(self._term_structure, self._discount_curve):
            self._swap = self._make_swap()
        self._earliest_date = self._swap.start_date()
        self._maturity_date = self._swap.maturity_date()

        last_coupon = self._swap.floating_leg()[-1]
        qassert.require(isinstance(last_coupon, MultipleResetsCoupon), "multiple-resets coupon expected")
        assert isinstance(last_coupon, MultipleResetsCoupon)
        index = self._ibor_index
        last_fixing_end_date = index.maturity_date(index.value_date(last_coupon.fixing_dates()[-1]))
        self._latest_relevant_date = self._latest_date = max(
            self._swap.fixed_leg()[-1].date(), last_coupon.date(), last_fixing_end_date
        )

    # --- BootstrapHelper interface ----------------------------------------

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        """# C++ parity: ``setTermStructure`` (multipleresetsswaphelper.cpp:88-97)."""
        relinked = ts is not self._term_structure
        super().set_term_structure(ts)
        if relinked or self._discounting_curve() is not self._swap_discounting_curve:
            with unobserved(self._term_structure, self._discount_curve):
                self._swap = self._make_swap()

    def implied_quote(self) -> float:
        """Fair fixed rate of the underlying swap.

        # C++ parity: ``impliedQuote`` (multipleresetsswaphelper.cpp:99-103).
        """
        qassert.require(self._term_structure is not None, "term structure not set")
        # The curve may have changed without a notification.
        self._swap.deep_update()
        return self._swap.fair_rate()

    # --- inspectors --------------------------------------------------------

    def swap(self) -> MultipleResetsSwap:
        """The underlying multiple-resets swap."""
        return self._swap

    def resets_per_coupon(self) -> int:
        return self._resets_per_coupon

    def averaging_method(self) -> RateAveraging:
        return self._averaging_method

    def spread(self) -> float:
        return self._spread

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(MultipleResetsSwapRateHelper, self, visitor):
            super().accept(visitor)


__all__ = ["MultipleResetsSwapRateHelper"]
