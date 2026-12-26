"""SwapRateHelper — bootstrap from par-swap rate quote.

# C++ parity: ql/termstructures/yield/ratehelpers.{hpp,cpp} class SwapRateHelper (v1.43).

The helper keeps a :class:`~pquantlib.instruments.vanilla_swap.VanillaSwap` with a zero
fixed rate and reads its dates and its implied quote off it:

    impliedQuote = -(floatLegNPV + spreadNPV) / (fixedLegBPS / 1e-4)
    latestRelevantDate = max(maturity, last_float_coupon.fixing_end_date())

The two last dates differ when the end of the last period is a holiday of the index only.
The dates follow the evaluation date, unless ``start_date`` and ``end_date`` are given.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.coupon_pricer import FloatingRateCouponPricer, set_coupon_pricer
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.patterns.observer import observe, unobserved
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap_helper import PillarChoice, RelativeDateBootstrapHelper
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.instruments.vanilla_swap import VanillaSwap

_ZERO_PERIOD = Period(0, TimeUnit.Days)
_BASIS_POINT = 1.0e-4


class SwapRateHelper(RelativeDateBootstrapHelper[YieldTermStructureProtocol]):
    """Par-swap rate helper."""

    def __init__(
        self,
        rate: Quote | float,
        tenor: Period | None = None,
        calendar: Calendar | None = None,
        fixed_frequency: Frequency | None = None,
        fixed_convention: BusinessDayConvention | None = None,
        fixed_day_count: DayCounter | None = None,
        ibor_index: IborIndex | None = None,
        swap_index: SwapIndex | None = None,
        spread: Quote | None = None,
        fwd_start: Period = _ZERO_PERIOD,
        discount_curve: YieldTermStructureProtocol | None = None,
        settlement_days: int | None = None,
        pillar: PillarChoice = PillarChoice.LastRelevantDate,
        custom_pillar_date: Date | None = None,
        end_of_month: bool = False,
        use_indexed_coupons: bool | None = None,
        float_convention: BusinessDayConvention | None = None,
        evaluation_date: Date | None = None,
        coupon_pricer: FloatingRateCouponPricer | None = None,
        *,
        start_date: Date | None = None,
        end_date: Date | None = None,
    ) -> None:
        # Path A: build from a SwapIndex (delegates the fixed-leg meta).
        if swap_index is not None:
            tenor = swap_index.tenor()
            calendar = swap_index.fixing_calendar()
            fixed_frequency = swap_index.fixed_leg_tenor().frequency()
            fixed_convention = swap_index.fixed_leg_convention()
            fixed_day_count = swap_index.fixed_leg_day_counter()
            ibor_index = swap_index.ibor_index()
        qassert.require(
            (tenor is not None or (start_date is not None and end_date is not None))
            and calendar is not None and fixed_frequency is not None
            and fixed_convention is not None and fixed_day_count is not None
            and ibor_index is not None,
            "SwapRateHelper: provide swap_index OR (tenor or start_date and end_date + calendar + fixed_frequency + "
            "fixed_convention + fixed_day_count + ibor_index)",
        )
        assert calendar is not None
        assert fixed_frequency is not None
        assert fixed_convention is not None
        assert fixed_day_count is not None
        assert ibor_index is not None
        qassert.require(
            start_date is None or fixed_frequency != Frequency.Once,
            "fixedFrequency == Once is not supported when passing explicit startDate and endDate",
        )
        super().__init__(rate, start_date is None, evaluation_date)

        # ``None`` is C++'s ``Null<Natural>()``: MakeVanillaSwap then derives
        # the spot date as ``index->valueDate(fixingCalendar.adjust(today))``
        # instead of advancing ``settlementDays`` on the FLOATING-leg calendar.
        # Those two agree only while the helper's calendar and the index's
        # fixing calendar coincide, so the distinction has to survive.
        self._settlement_days: int | None = settlement_days
        self._tenor: Period = tenor if tenor is not None else _ZERO_PERIOD
        self._start_date: Date | None = start_date
        self._end_date: Date | None = end_date
        self._calendar: Calendar = calendar
        self._fixed_frequency: Frequency = fixed_frequency
        self._fixed_convention: BusinessDayConvention = fixed_convention
        self._fixed_day_count: DayCounter = fixed_day_count
        self._ibor_index: IborIndex = ibor_index.clone(None)
        self._spread: Quote | None = spread
        self._fwd_start: Period = fwd_start
        self._swap_discounting_curve: YieldTermStructureProtocol | None = None
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self._end_of_month: bool = end_of_month
        self._use_indexed_coupons: bool | None = use_indexed_coupons
        self._float_convention: BusinessDayConvention | None = float_convention
        self._coupon_pricer: FloatingRateCouponPricer | None = coupon_pricer
        self._pillar_choice: PillarChoice = pillar

        # The helper hears of new fixings, but not of the curve being bootstrapped.
        observe(self, self._ibor_index)
        observe(self, spread)
        observe(self, discount_curve)
        observe(self, coupon_pricer)

        self._pillar_date = custom_pillar_date
        self._swap: VanillaSwap
        self._initialize_dates_at_construction()

    # --- swap and dates --------------------------------------------------------

    def _discounting_curve(self) -> YieldTermStructureProtocol | None:
        """The curve given for discounting if there is one, else the curve being bootstrapped."""
        given = linked(self._discount_curve)
        return self._term_structure if given is None else given

    def _make_swap(self) -> VanillaSwap:
        """The swap on the curve being bootstrapped, or on none before there is one.

        # C++ parity: first half of ``initializeDates`` (ratehelpers.cpp:553-585).
        """
        # Local import: termstructures/ should not depend on instruments/.
        from pquantlib.instruments.make_vanilla_swap import make_vanilla_swap  # noqa: PLC0415
        from pquantlib.instruments.simplify_notification_graph import (  # noqa: PLC0415
            simplify_notification_graph,
        )

        # C++: withFixedLegTenor(fixedFrequency_ == Once ? tenor_ : Period(fixedFrequency_)).
        fixed_tenor = (
            self._tenor
            if self._fixed_frequency == Frequency.Once
            else Period.from_frequency(self._fixed_frequency)
        )
        curve = self._term_structure
        self._swap_discounting_curve = self._discounting_curve()
        # The spread is left out: it may be a quote, and change.
        swap = make_vanilla_swap(
            swap_tenor=self._tenor,
            ibor_index=self._ibor_index.clone(curve),
            fixed_rate=0.0,
            forward_start=self._fwd_start,
            effective_date=self._start_date,
            termination_date=self._end_date,
            fixed_leg_tenor=fixed_tenor,
            fixed_leg_calendar=self._calendar,
            fixed_leg_day_count=self._fixed_day_count,
            fixed_leg_convention=self._fixed_convention,
            fixed_leg_termination_convention=self._fixed_convention,
            fixed_leg_end_of_month=self._end_of_month,
            floating_leg_calendar=self._calendar,
            floating_leg_convention=self._float_convention,
            floating_leg_termination_convention=self._float_convention,
            floating_leg_end_of_month=self._end_of_month,
            discount_curve=self._swap_discounting_curve,
            use_indexed_coupons=self._use_indexed_coupons,
            evaluation_date=self._evaluation_date,
            settlement_days=self._settlement_days if self._start_date is None else None,
        )
        if self._coupon_pricer is not None:
            set_coupon_pricer(swap.floating_leg(), self._coupon_pricer)
        simplify_notification_graph(swap, unregister_coupons=True)
        return swap

    def _initialize_dates(self) -> None:
        """# C++ parity: ``SwapRateHelper::initializeDates`` (ratehelpers.cpp:553-624)."""
        with unobserved(self._term_structure, self._discount_curve):
            self._swap = self._make_swap()
        self._earliest_date = self._swap.start_date()
        self._maturity_date = self._swap.maturity_date()
        last_coupon = self._swap.floating_leg()[-1]
        assert isinstance(last_coupon, IborCoupon)
        self._latest_relevant_date = max(self._maturity_date, last_coupon.fixing_end_date())
        self._apply_pillar_choice(self._pillar_choice)

    # --- BootstrapHelper interface --------------------------------------------

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        """# C++ parity: ``setTermStructure`` (ratehelpers.cpp:626-640)."""
        relinked = ts is not self._term_structure
        super().set_term_structure(ts)
        if relinked or self._discounting_curve() is not self._swap_discounting_curve:
            with unobserved(self._term_structure, self._discount_curve):
                self._swap = self._make_swap()

    def implied_quote(self) -> float:
        """The fixed rate that makes the swap worth nothing.

        # C++ parity: ``impliedQuote`` (ratehelpers.cpp:642-655).
        """
        qassert.require(self._term_structure is not None, "term structure not set")
        # The curve may have changed without a notification.
        self._swap.deep_update()
        floating_leg_npv = self._swap.floating_leg_npv()
        spread_npv = self._swap.floating_leg_bps() / _BASIS_POINT * self.spread()
        return -(floating_leg_npv + spread_npv) / (self._swap.fixed_leg_bps() / _BASIS_POINT)

    # --- inspectors ----------------------------------------------------------

    def spread(self) -> float:
        return 0.0 if self._spread is None else self._spread.value()

    def swap(self) -> VanillaSwap:
        """The underlying swap, without the spread."""
        return self._swap

    def forward_start(self) -> Period:
        return self._fwd_start

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(SwapRateHelper, self, visitor):
            super().accept(visitor)
