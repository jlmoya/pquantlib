"""OISRateHelper — bootstrap from an OIS rate quote.

# C++ parity: ql/termstructures/yield/oisratehelper.{hpp,cpp} (v1.44.1).

The second C++ constructor, with a start and an end date instead of settlement
days and a tenor, is :meth:`OISRateHelper.from_dates`.

Python divergence from C++: this port has no relinkable ``Handle``, so the swap
is built again when the helper is given another curve.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.coupon_pricer import set_coupon_pricer
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.exceptions import LibraryException
from pquantlib.math.ieee import divide
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import unobserved
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice, RelativeDateBootstrapHelper
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.cashflows.coupon_pricer import FloatingRateCouponPricer
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.overnight_index import OvernightIndex
    from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
    from pquantlib.time.calendar import Calendar

_ZERO_PERIOD = Period(0, TimeUnit.Days)
_BASIS_POINT = 1.0e-4


class OISRateHelper(RelativeDateBootstrapHelper[YieldTermStructureProtocol]):
    """Rate helper for bootstrapping over overnight indexed swap rates.

    ``settlement_days=None`` leaves the start date to ``MakeOIS``, and
    ``lookback_days=None`` stands for the index's own fixing days. The other
    arguments that default to ``None`` keep the default of ``MakeOIS``.

    ``start_date`` and ``end_date`` are for :meth:`from_dates`.
    ``evaluation_date`` is an addition of this port: the date to start from
    instead of the global evaluation date.
    """

    def __init__(
        self,
        settlement_days: int | None,
        tenor: Period,
        fixed_rate: Quote | float,
        overnight_index: OvernightIndex,
        discount_curve: YieldTermStructureProtocol | None = None,
        telescopic_value_dates: bool = False,
        payment_lag: int = 0,
        payment_convention: BusinessDayConvention = BusinessDayConvention.Following,
        payment_frequency: Frequency = Frequency.Annual,
        payment_calendar: Calendar | None = None,
        forward_start: Period = _ZERO_PERIOD,
        overnight_spread: Quote | float = 0.0,
        pillar: PillarChoice = PillarChoice.LastRelevantDate,
        custom_pillar_date: Date | None = None,
        averaging_method: RateAveraging = RateAveraging.Compound,
        end_of_month: bool | None = None,
        fixed_payment_frequency: Frequency | None = None,
        fixed_calendar: Calendar | None = None,
        lookback_days: int | None = None,
        lockout_days: int = 0,
        apply_observation_shift: bool = False,
        pricer: FloatingRateCouponPricer | None = None,
        rule: DateGeneration = DateGeneration.Backward,
        overnight_calendar: Calendar | None = None,
        convention: BusinessDayConvention = BusinessDayConvention.ModifiedFollowing,
        fixed_day_count: DayCounter | None = None,
        *,
        start_date: Date | None = None,
        end_date: Date | None = None,
        evaluation_date: Date | None = None,
    ) -> None:
        super().__init__(fixed_rate, update_dates=start_date is None and evaluation_date is None)
        self._settlement_days: int | None = settlement_days
        self._tenor: Period = tenor
        self._start_date: Date | None = start_date
        self._end_date: Date | None = end_date
        self._evaluation_date: Date | None = evaluation_date
        # On no curve: the curve under construction must not notify the helper.
        self._overnight_index: OvernightIndex = overnight_index.clone(None)
        self._swap_discounting_curve: YieldTermStructureProtocol | None = None
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self._telescopic_value_dates: bool = telescopic_value_dates
        self._payment_lag: int = payment_lag
        self._payment_convention: BusinessDayConvention = payment_convention
        self._payment_frequency: Frequency = payment_frequency
        self._payment_calendar: Calendar | None = payment_calendar
        self._forward_start: Period = forward_start
        self._overnight_spread: Quote = (
            overnight_spread if isinstance(overnight_spread, Quote) else SimpleQuote(overnight_spread)
        )
        self._pillar_choice: PillarChoice = pillar
        self._averaging_method: RateAveraging = averaging_method
        self._end_of_month: bool | None = end_of_month
        self._fixed_payment_frequency: Frequency | None = fixed_payment_frequency
        self._fixed_calendar: Calendar | None = fixed_calendar
        self._overnight_calendar: Calendar | None = overnight_calendar
        self._convention: BusinessDayConvention = convention
        self._fixed_day_count: DayCounter | None = fixed_day_count
        self._lookback_days: int | None = lookback_days
        self._lockout_days: int = lockout_days
        self._apply_observation_shift: bool = apply_observation_shift
        self._pricer: FloatingRateCouponPricer | None = pricer
        self._rule: DateGeneration = rule

        self._overnight_index.register_with(self)
        register = getattr(discount_curve, "register_with", None)
        if register is not None:
            register(self)
        self._overnight_spread.register_with(self)

        self._pillar_date = custom_pillar_date
        self._swap: OvernightIndexedSwap
        try:
            self._initialize_dates()
        except LibraryException:
            # A traceback can keep the failed helper alive; it must not go on
            # to answer changes of the evaluation date.
            self._update_dates = False
            raise
        self._eval_date_at_last_init = ObservableSettings().evaluation_date_or_today()

    @classmethod
    def from_dates(
        cls,
        start_date: Date,
        end_date: Date,
        fixed_rate: Quote | float,
        overnight_index: OvernightIndex,
        discount_curve: YieldTermStructureProtocol | None = None,
        telescopic_value_dates: bool = False,
        payment_lag: int = 0,
        payment_convention: BusinessDayConvention = BusinessDayConvention.Following,
        payment_frequency: Frequency = Frequency.Annual,
        payment_calendar: Calendar | None = None,
        overnight_spread: Quote | float = 0.0,
        pillar: PillarChoice = PillarChoice.LastRelevantDate,
        custom_pillar_date: Date | None = None,
        averaging_method: RateAveraging = RateAveraging.Compound,
        end_of_month: bool | None = None,
        fixed_payment_frequency: Frequency | None = None,
        fixed_calendar: Calendar | None = None,
        lookback_days: int | None = None,
        lockout_days: int = 0,
        apply_observation_shift: bool = False,
        pricer: FloatingRateCouponPricer | None = None,
        rule: DateGeneration = DateGeneration.Backward,
        overnight_calendar: Calendar | None = None,
        convention: BusinessDayConvention = BusinessDayConvention.ModifiedFollowing,
        fixed_day_count: DayCounter | None = None,
    ) -> OISRateHelper:
        """Helper for a swap between two given dates.

        Its dates do not move with the evaluation date.

        # C++ parity: the constructor taking ``startDate`` and ``endDate``
        # (oisratehelper.cpp:73-109).
        """
        return cls(
            None,
            _ZERO_PERIOD,
            fixed_rate,
            overnight_index,
            discount_curve,
            telescopic_value_dates,
            payment_lag,
            payment_convention,
            payment_frequency,
            payment_calendar,
            _ZERO_PERIOD,
            overnight_spread,
            pillar,
            custom_pillar_date,
            averaging_method,
            end_of_month,
            fixed_payment_frequency,
            fixed_calendar,
            lookback_days,
            lockout_days,
            apply_observation_shift,
            pricer,
            rule,
            overnight_calendar,
            convention,
            fixed_day_count,
            start_date=start_date,
            end_date=end_date,
        )

    # --- swap and dates --------------------------------------------------------

    def _discounting_curve(self) -> YieldTermStructureProtocol | None:
        """The curve given for discounting if there is one, else the curve being bootstrapped."""
        given = linked(self._discount_curve)
        return self._term_structure if given is None else given

    def _make_swap(self) -> OvernightIndexedSwap:
        """The swap on the curve being bootstrapped, or on none before there is one.

        # C++ parity: first half of ``initializeDates`` (oisratehelper.cpp:134-173).
        """
        # Local import: termstructures/ should not depend on instruments/ at
        # module-load time.
        from pquantlib.instruments.make_ois import MakeOIS  # noqa: PLC0415
        from pquantlib.instruments.simplify_notification_graph import (  # noqa: PLC0415
            simplify_notification_graph,
        )

        curve = self._term_structure
        # The spread is left out: it may be a quote, and change.
        builder = (
            MakeOIS(self._tenor, self._overnight_index.clone(curve), 0.0, self._forward_start)
            .with_telescopic_value_dates(self._telescopic_value_dates)
            .with_payment_lag(self._payment_lag)
            .with_payment_adjustment(self._payment_convention)
            .with_payment_frequency(self._payment_frequency)
            .with_averaging_method(self._averaging_method)
            .with_lookback_days(self._lookback_days)
            .with_lockout_days(self._lockout_days)
            .with_rule(self._rule)
            .with_convention(self._convention)
            .with_termination_date_convention(self._convention)
            .with_observation_shift(self._apply_observation_shift)
        )
        self._swap_discounting_curve = discount = self._discounting_curve()
        if discount is not None:
            builder.with_discounting_term_structure(discount)
        if self._payment_calendar is not None:
            builder.with_payment_calendar(self._payment_calendar)
        if self._end_of_month is not None:
            builder.with_end_of_month(self._end_of_month)
        if self._fixed_payment_frequency is not None:
            builder.with_fixed_leg_payment_frequency(self._fixed_payment_frequency)
        if self._fixed_calendar is not None:
            builder.with_fixed_leg_calendar(self._fixed_calendar)
        if self._fixed_day_count is not None:
            builder.with_fixed_leg_day_count(self._fixed_day_count)
        if self._overnight_calendar is not None:
            builder.with_overnight_leg_calendar(self._overnight_calendar)
        if self._end_date is not None:
            builder.with_termination_date(self._end_date)
        if self._start_date is not None:
            builder.with_effective_date(self._start_date)
        elif self._settlement_days is not None:
            builder.with_settlement_days(self._settlement_days)
        if self._evaluation_date is not None:
            builder.with_evaluation_date(self._evaluation_date)
        swap = builder.build()
        if self._pricer is not None:
            set_coupon_pricer(swap.overnight_leg(), self._pricer)
        simplify_notification_graph(swap, unregister_coupons=True)
        return swap

    def _initialize_dates(self) -> None:
        """# C++ parity: ``initializeDates`` (oisratehelper.cpp:128-209)."""
        with unobserved(self._term_structure, self._discount_curve):
            self._swap = self._make_swap()
        self._earliest_date = self._swap.start_date()
        self._maturity_date = self._swap.maturity_date()

        last_coupon = self._swap.overnight_leg()[-1]
        assert isinstance(last_coupon, OvernightIndexedCoupon)
        last_payment_date = max(last_coupon.date(), self._swap.fixed_leg()[-1].date())
        index = self._overnight_index
        fixing_end_date = index.maturity_date(index.value_date(last_coupon.fixing_date()))
        latest_relevant_date = max(self._maturity_date, last_payment_date, fixing_end_date)
        self._latest_relevant_date = latest_relevant_date
        self._latest_date = latest_relevant_date

        if self._pillar_choice == PillarChoice.MaturityDate:
            self._pillar_date = self._maturity_date
        elif self._pillar_choice == PillarChoice.LastRelevantDate:
            self._pillar_date = latest_relevant_date
        elif self._pillar_choice == PillarChoice.CustomDate:
            # The pillar date was assigned at construction.
            pillar_date = self._pillar_date or Date()
            qassert.require(
                pillar_date >= self._earliest_date,
                f"pillar date ({pillar_date}) must be later than or equal to the instrument's "
                f"earliest date ({self._earliest_date})",
            )
            qassert.require(
                pillar_date <= latest_relevant_date,
                f"pillar date ({pillar_date}) must be before or equal to the instrument's "
                f"latest relevant date ({latest_relevant_date})",
            )
        else:
            qassert.fail(f"unknown Pillar::Choice({int(self._pillar_choice)})")

    # --- BootstrapHelper interface ----------------------------------------------

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        """# C++ parity: ``setTermStructure`` (oisratehelper.cpp:211-225)."""
        relinked = ts is not self._term_structure
        super().set_term_structure(ts)
        if relinked or self._discounting_curve() is not self._swap_discounting_curve:
            with unobserved(self._term_structure, self._discount_curve):
                self._swap = self._make_swap()

    def implied_quote(self) -> float:
        """The fixed rate that makes the swap worth nothing.

        # C++ parity: ``impliedQuote`` (oisratehelper.cpp:227-239).
        """
        qassert.require(self._term_structure is not None, "term structure not set")
        # The curve may have changed without a notification.
        self._swap.deep_update()
        floating_leg_npv = self._swap.overnight_leg_npv()
        spread_npv = self._swap.overnight_leg_bps() / _BASIS_POINT * self._overnight_spread.value()
        return divide(-(floating_leg_npv + spread_npv), self._swap.fixed_leg_bps() / _BASIS_POINT)

    # --- inspectors ---------------------------------------------------------------

    def swap(self) -> OvernightIndexedSwap:
        """The underlying swap, without the spread."""
        return self._swap

    def telescopic_value_dates(self) -> bool:
        return self._telescopic_value_dates

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(OISRateHelper, self, visitor):
            super().accept(visitor)


__all__ = ["OISRateHelper"]
