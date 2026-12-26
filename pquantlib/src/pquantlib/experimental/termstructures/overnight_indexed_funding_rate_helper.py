"""OvernightIndexedFundingRateHelper: a funding margin over a compounded overnight rate.

# C++ parity: ql/experimental/termstructures/overnightindexedfundingratehelper.{hpp,cpp} (v1.44.1).

The underlying instrument exchanges principal at the start and at the end, and pays the overnight rate plus the quoted
margin periodically. All payments, also the exchanges, have the same payment lag.

The overnight rate is projected from the curve of the index, which must have one. The curve being bootstrapped
discounts all cash flows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from pquantlib import qassert
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon, OvernightLeg
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.instruments.swap import BASIS_POINT, Swap
from pquantlib.math.ieee import divide
from pquantlib.patterns.observer import observe
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.bootstrap_helper import PillarChoice, RelativeDateBootstrapHelper
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure, linked
from pquantlib.termstructures.yield_._helper_curves import link_curves
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.overnight_index import OvernightIndex
    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.date import Date

_ZERO_PERIOD = Period(0, TimeUnit.Days)
_FOLLOWING = BusinessDayConvention.Following


@final
class OvernightIndexedFundingRateHelper(RelativeDateBootstrapHelper["YieldTermStructureProtocol"]):
    """Rate helper for funding margins over a compounded overnight rate.

    ``payment_day_counter=None`` stands for the day counter of the index. ``start_date`` and ``end_date`` are for
    :meth:`from_dates`.

    # C++ parity: ``OvernightIndexedFundingRateHelper`` (overnightindexedfundingratehelper.hpp:34-103).
    """

    def __init__(
        self,
        margin: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        overnight_index: OvernightIndex | None,
        payment_tenor: Period,
        payment_day_counter: DayCounter | None,
        payment_lag: int = 0,
        telescopic_value_dates: bool = False,
        rule: DateGeneration = DateGeneration.Backward,
        pillar: PillarChoice = PillarChoice.LastRelevantDate,
        custom_pillar_date: Date | None = None,
        *,
        start_date: Date | None = None,
        end_date: Date | None = None,
    ) -> None:
        qassert.require(overnight_index is not None, "null overnight index")
        assert overnight_index is not None
        qassert.require(
            linked(overnight_index.forecast_term_structure()) is not None,
            "the overnight index must have a forwarding curve",
        )
        qassert.require(payment_tenor.length > 0, "non-positive payment tenor")
        qassert.require(payment_lag >= 0, "negative payment lag")
        super().__init__(margin, update_dates=start_date is None)
        self._tenor: Period = tenor
        self._settlement_days: int = settlement_days
        self._start_date: Date | None = start_date
        self._end_date: Date | None = end_date
        self._calendar: Calendar = calendar
        self._convention: BusinessDayConvention = convention
        self._end_of_month: bool = end_of_month
        self._overnight_index: OvernightIndex = overnight_index
        self._payment_tenor: Period = payment_tenor
        self._payment_day_counter: DayCounter | None = payment_day_counter
        self._payment_lag: int = payment_lag
        self._telescopic_value_dates: bool = telescopic_value_dates
        self._rule: DateGeneration = rule
        self._pillar_choice: PillarChoice = pillar
        self._discount = RelinkableYieldTermStructure()
        self._swap: Swap
        observe(self, overnight_index)

        self._pillar_date = custom_pillar_date
        self._initialize_dates_at_construction()

    @classmethod
    def from_dates(
        cls,
        margin: Quote | float,
        start_date: Date,
        end_date: Date,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        overnight_index: OvernightIndex | None,
        payment_tenor: Period,
        payment_day_counter: DayCounter | None,
        payment_lag: int = 0,
        telescopic_value_dates: bool = False,
        rule: DateGeneration = DateGeneration.Backward,
        pillar: PillarChoice = PillarChoice.LastRelevantDate,
        custom_pillar_date: Date | None = None,
    ) -> OvernightIndexedFundingRateHelper:
        """Helper between two given dates, which do not move with the evaluation date.

        # C++ parity: the constructor taking ``startDate`` and ``endDate``
        # (overnightindexedfundingratehelper.cpp:53-73).
        """
        return cls(
            margin,
            _ZERO_PERIOD,
            0,
            calendar,
            convention,
            end_of_month,
            overnight_index,
            payment_tenor,
            payment_day_counter,
            payment_lag,
            telescopic_value_dates,
            rule,
            pillar,
            custom_pillar_date,
            start_date=start_date,
            end_date=end_date,
        )

    def _effective_and_termination_date(self) -> tuple[Date, Date]:
        if self._start_date is not None and self._end_date is not None:
            return self._start_date, self._end_date
        effective_date = self._calendar.advance(self._today(), self._settlement_days, TimeUnit.Days, _FOLLOWING)
        return effective_date, effective_date + self._tenor

    def _initialize_dates(self) -> None:
        """# C++ parity: ``initializeDates`` (overnightindexedfundingratehelper.cpp:90-156)."""
        effective_date, termination_date = self._effective_and_termination_date()
        qassert.require(effective_date < termination_date, "start date must be before end date")
        schedule = (
            MakeSchedule()
            .from_date(effective_date)
            .to(termination_date)
            .with_tenor(self._payment_tenor)
            .with_calendar(self._calendar)
            .with_convention(self._convention)
            .with_termination_date_convention(self._convention)
            .with_end_of_month(self._end_of_month)
            .with_rule(self._rule)
            .build()
        )
        index = self._overnight_index
        builder = (
            OvernightLeg(schedule, index)
            .with_notionals(100.0)
            .with_payment_calendar(self._calendar)
            .with_payment_adjustment(_FOLLOWING)
            .with_payment_lag(self._payment_lag)
            .with_telescopic_value_dates(self._telescopic_value_dates)
            .with_averaging_method(RateAveraging.Compound)
        )
        if self._payment_day_counter is not None:
            builder.with_payment_day_counter(self._payment_day_counter)
        overnight_leg = builder.build()

        last_coupon = overnight_leg[-1]
        qassert.require(isinstance(last_coupon, OvernightIndexedCoupon), "expected an overnight indexed coupon")
        assert isinstance(last_coupon, OvernightIndexedCoupon)
        initial_payment_date = self._calendar.advance(
            schedule.start_date, self._payment_lag, TimeUnit.Days, _FOLLOWING
        )
        final_payment_date = last_coupon.date()
        last_fixing_end_date = index.maturity_date(index.value_date(last_coupon.fixing_date()))

        self._earliest_date = schedule.start_date
        self._maturity_date = schedule.end_date
        self._latest_relevant_date = max(final_payment_date, last_fixing_end_date)
        self._set_pillar_date(self._earliest_date, self._maturity_date, self._latest_relevant_date)

        self._swap = Swap.from_legs(
            overnight_leg,
            [SimpleCashFlow(100.0, initial_payment_date), SimpleCashFlow(-100.0, final_payment_date)],
        )
        self._swap.set_pricing_engine(
            DiscountingSwapEngine(self._discount, include_settlement_date_flows=True)
        )

    def _set_pillar_date(self, earliest: Date, maturity: Date, latest_relevant: Date) -> None:
        if self._pillar_choice == PillarChoice.MaturityDate:
            self._pillar_date = maturity
        elif self._pillar_choice == PillarChoice.LastRelevantDate:
            self._pillar_date = latest_relevant
        elif self._pillar_choice == PillarChoice.CustomDate:
            # The pillar date was assigned at construction.
            pillar = self._pillar_date
            qassert.require(
                pillar is not None and pillar >= earliest, "pillar date must not be before the start date"
            )
            assert pillar is not None
            qassert.require(pillar <= latest_relevant, "pillar date must not be after the latest relevant date")
        else:
            qassert.fail(f"unknown Pillar::Choice({int(self._pillar_choice)})")
        self._latest_date = self._pillar_date

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        # All swaps, including those returned before a date roll, share the link.
        # C++ parity: overnightindexedfundingratehelper.cpp:153-162 (v1.44.1).
        link_curves(ts, self._discount)
        super().set_term_structure(ts)

    def implied_quote(self) -> float:
        """The margin (in absolute rate) that makes the swap worth nothing."""
        qassert.require(self._term_structure is not None, "term structure not set")
        # The curve may have changed without a notification.
        self._swap.deep_update()
        return -divide(self._swap.npv(), self._swap.leg_bps(0)) * BASIS_POINT

    def swap(self) -> Swap:
        """The overnight leg, and the exchanges of principal as the second leg."""
        return self._swap

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(OvernightIndexedFundingRateHelper, self, visitor):
            super().accept(visitor)


__all__ = ["OvernightIndexedFundingRateHelper"]
