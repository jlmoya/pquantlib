"""BMASwapRateHelper — bootstrap from a quoted BMA/Libor fraction.

# C++ parity: ql/termstructures/yield/ratehelpers.{hpp,cpp} class
# BMASwapRateHelper (v1.44.1).

The quote is the fraction of Libor that a BMA swap of the given tenor trades
at. The helper builds a :class:`~pquantlib.instruments.bma_swap.BMASwap` with
an arbitrary Libor fraction and reports ``swap.fair_libor_fraction()`` as the
implied quote.

**The dates are not the dates of the swap.** ``latest_date`` is the value date
of the Wednesday *after* the adjusted maturity of the swap, 2 to 8 days later;
a maturity that already falls on a Wednesday jumps a full week.

**Two curves are in play.** The BMA leg forecasts on the curve being
bootstrapped; the Libor leg forecasts on, and the swap discounts on, the
forwarding curve of the Ibor index.

C++ links a handle to the curve being bootstrapped; here the swap is built
again on that curve, as in ``SwapRateHelper``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.patterns.observer import observe, unobserved
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.termstructures.bootstrap_helper import RelativeDateBootstrapHelper
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.instruments.bma_swap import BMASwap
    from pquantlib.quotes.quote import Quote
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.period import Period

#: The value cancels in ``fair_libor_fraction``, but not its rounding, so it has to be that of C++.
_ARBITRARY_LIBOR_FRACTION = 0.75


class BMASwapRateHelper(RelativeDateBootstrapHelper[YieldTermStructureProtocol]):
    """Rate helper bootstrapping over BMA swap rates.

    # C++ parity: ``class BMASwapRateHelper : public RelativeDateRateHelper``
    # (ratehelpers.hpp:294-333).
    """

    def __init__(
        self,
        libor_fraction: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        # BMA leg
        bma_period: Period,
        bma_convention: BusinessDayConvention,
        bma_day_count: DayCounter,
        bma_index: BMAIndex,
        # Libor leg
        ibor_index: IborIndex,
    ) -> None:
        super().__init__(libor_fraction)
        self._tenor: Period = tenor
        self._settlement_days: int = settlement_days
        self._calendar: Calendar = calendar
        self._bma_period: Period = bma_period
        self._bma_convention: BusinessDayConvention = bma_convention
        self._bma_day_count: DayCounter = bma_day_count
        self._bma_index: BMAIndex = bma_index
        self._ibor_index: IborIndex = ibor_index
        self._swap: BMASwap

        observe(self, ibor_index)
        observe(self, bma_index)
        self._initialize_dates_at_construction()

    # --- swap and dates ----------------------------------------------------

    def _make_swap(self) -> BMASwap:
        """The swap on the curve being bootstrapped, or on none before there is one.

        # C++ parity: the middle of ``initializeDates`` (ratehelpers.cpp:680-710).
        """
        # Local import: termstructures/ should not depend on instruments/ or
        # pricingengines/ at module-load time.
        from pquantlib.instruments.bma_swap import BMASwap  # noqa: PLC0415
        from pquantlib.instruments.swap import SwapType  # noqa: PLC0415
        from pquantlib.pricingengines.swap.discounting_swap_engine import (  # noqa: PLC0415
            DiscountingSwapEngine,
        )

        start = self.earliest_date()
        maturity = start + self._tenor
        ibor_index = self._ibor_index
        bma_schedule = (
            MakeSchedule()
            .from_date(start)
            .to(maturity)
            .with_tenor(self._bma_period)
            .with_calendar(self._bma_index.fixing_calendar())
            .with_convention(self._bma_convention)
            .backwards()
            .build()
        )
        libor_schedule = (
            MakeSchedule()
            .from_date(start)
            .to(maturity)
            .with_tenor(ibor_index.tenor())
            .with_calendar(ibor_index.fixing_calendar())
            .with_convention(ibor_index.business_day_convention())
            .with_end_of_month(ibor_index.end_of_month())
            .backwards()
            .build()
        )
        swap = BMASwap(
            SwapType.Payer,
            100.0,
            libor_schedule,
            _ARBITRARY_LIBOR_FRACTION,
            0.0,
            ibor_index,
            ibor_index.day_counter(),
            bma_schedule,
            BMAIndex(self._term_structure),  # type: ignore[arg-type]
            self._bma_day_count,
        )
        swap.set_pricing_engine(DiscountingSwapEngine(ibor_index.forecast_term_structure()))
        return swap

    def _initialize_dates(self) -> None:
        """# C++ parity: ``initializeDates`` (ratehelpers.cpp:674-719).

        The maturity, latest relevant and pillar dates stay unset, so they are
        the latest date.
        """
        # From the evaluation date itself, also when it is not a business day.
        self._earliest_date = self._calendar.advance(
            self._today(), self._settlement_days, TimeUnit.Days, BusinessDayConvention.Following
        )
        with unobserved(self._term_structure):
            self._swap = self._make_swap()
        d = self._calendar.adjust(self._swap.maturity_date(), BusinessDayConvention.Following)
        w = int(d.weekday())
        next_wednesday = d + (11 - w) if w >= 4 else d + (4 - w)
        index = BMAIndex()
        self._latest_date = index.value_date(index.fixing_calendar().adjust(next_wednesday))

    # --- BootstrapHelper interface ----------------------------------------

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        relinked = ts is not self._term_structure
        super().set_term_structure(ts)
        if relinked:
            with unobserved(self._term_structure):
                self._swap = self._make_swap()

    def implied_quote(self) -> float:
        """Fair Libor fraction of the swap.

        # C++ parity: ``impliedQuote`` (ratehelpers.cpp:732-737).
        """
        qassert.require(self._term_structure is not None, "term structure not set")
        # The curve may have changed without a notification.
        self._swap.deep_update()
        return self._swap.fair_libor_fraction()

    # --- inspectors --------------------------------------------------------

    def swap(self) -> BMASwap:
        """The underlying BMA swap."""
        return self._swap

    def bma_index(self) -> BMAIndex:
        return self._bma_index

    def ibor_index(self) -> IborIndex:
        return self._ibor_index

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(BMASwapRateHelper, self, visitor):
            super().accept(visitor)


__all__ = ["BMASwapRateHelper"]
