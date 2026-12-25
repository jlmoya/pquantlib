"""Bootstrap helpers for default-probability term structures.

# C++ parity: ql/termstructures/credit/defaultprobabilityhelpers.{hpp,cpp} (v1.43).

- ``CdsHelper`` — base class. Builds the schedule from the evaluation date and
  a credit-default swap on it, priced with the midpoint or the ISDA engine.
- ``SpreadCdsHelper`` — quotes the running spread.
- ``UpfrontCdsHelper`` — quotes the upfront, given a running spread.

When the evaluation date moves, the dates and the swap follow.
"""

from __future__ import annotations

from abc import abstractmethod

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.credit_default_swap import (
    CreditDefaultSwap,
    PricingModel,
    ProtectionSide,
    cds_maturity,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.isda_cds_engine import (
    AccrualBias,
    ForwardsInCouponPeriod,
    IsdaCdsEngine,
    NumericalFix,
)
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap_helper import RelativeDateBootstrapHelper
from pquantlib.termstructures.credit.default_probability_term_structure import (
    DefaultProbabilityTermStructure,
)
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit


class CdsHelper(RelativeDateBootstrapHelper[DefaultProbabilityTermStructure]):
    """Base class for CDS bootstrap helpers.

    # C++ parity: defaultprobabilityhelpers.hpp:48-128.

    ``settlement_days`` is the number of calendar days from the evaluation date
    to the start of protection: 1 before the 2009 Big Bang, 0 since then.
    ``start_date`` fixes the start of the schedule and the date from which the
    maturity is counted, for example for an off-the-run index.
    """

    def __init__(
        self,
        quote: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        frequency: Frequency,
        payment_convention: BusinessDayConvention,
        rule: DateGeneration,
        day_counter: DayCounter,
        recovery_rate: float,
        discount_curve: YieldTermStructure,
        settles_accrual: bool = True,
        pays_at_default_time: bool = True,
        start_date: Date | None = None,
        last_period_day_counter: DayCounter | None = None,
        rebates_accrual: bool = True,
        model: PricingModel = PricingModel.Midpoint,
    ) -> None:
        super().__init__(quote)
        self._tenor: Period = tenor
        self._settlement_days: int = settlement_days
        self._calendar: Calendar = calendar
        self._frequency: Frequency = frequency
        self._payment_convention: BusinessDayConvention = payment_convention
        self._rule: DateGeneration = rule
        self._day_counter: DayCounter = day_counter
        self._recovery_rate: float = recovery_rate
        self._discount_curve: YieldTermStructure = discount_curve
        self._settles_accrual: bool = settles_accrual
        self._pays_at_default_time: bool = pays_at_default_time
        self._last_period_day_counter: DayCounter | None = last_period_day_counter
        self._rebates_accrual: bool = rebates_accrual
        self._model: PricingModel = model
        self._explicit_start_date: Date | None = start_date

        self._swap: CreditDefaultSwap | None = None
        self._swap_is_stale: bool = False

        try:
            self._initialize_dates()
        except LibraryException:
            # The traceback may keep this helper alive; it must not answer the settings.
            ObservableSettings().unregister_with(self)
            raise
        discount_curve.register_with(self)

    def _initialize_dates(self) -> None:
        """C++ parity: defaultprobabilityhelpers.cpp:75-108."""
        self._evaluation_date: Date = ObservableSettings().evaluation_date_or_today()
        self._protection_start: Date = self._evaluation_date + self._settlement_days

        explicit_start = self._explicit_start_date
        has_start = explicit_start is not None and explicit_start != Date()

        start_date = (
            explicit_start if has_start and explicit_start is not None else self._protection_start
        )
        if self._rule not in (DateGeneration.CDS, DateGeneration.CDS2015):
            start_date = self._calendar.adjust(start_date, self._payment_convention)

        if self._rule in (DateGeneration.CDS2015, DateGeneration.CDS, DateGeneration.OldCDS):
            ref_date = (
                explicit_start if has_start and explicit_start is not None
                else self._evaluation_date
            )
            end_date = cds_maturity(ref_date, self._tenor, self._rule)
        else:
            ref_date = (
                explicit_start + self._settlement_days
                if has_start and explicit_start is not None
                else self._protection_start
            )
            end_date = ref_date + self._tenor

        self._schedule: Schedule = Schedule.from_rule(
            effective_date=start_date,
            termination_date=end_date,
            tenor=Period.from_frequency(self._frequency),
            calendar=self._calendar,
            convention=self._payment_convention,
            termination_date_convention=BusinessDayConvention.Unadjusted,
            rule=self._rule,
            end_of_month=False,
        )
        self._earliest_date = self._schedule.dates[0]
        self._latest_date = self._calendar.adjust(
            self._schedule.dates[-1], self._payment_convention
        )
        if self._model == PricingModel.ISDA:
            self._latest_date = self._latest_date + 1

    def set_term_structure(self, ts: DefaultProbabilityTermStructure) -> None:
        """C++ parity: defaultprobabilityhelpers.cpp:60-68."""
        super().set_term_structure(ts)
        self._reset_engine()

    def update(self) -> None:
        """C++ parity: defaultprobabilityhelpers.cpp:70-73.

        C++ builds a new swap here. A discount curve that bootstraps notifies at
        every step in this port, so the swap is only marked, and built on demand.
        """
        super().update()
        self._swap_is_stale = True

    @abstractmethod
    def _make_swap(self) -> CreditDefaultSwap:
        """The swap that the quote refers to, without a pricing engine."""

    def _reset_engine(self) -> None:
        """Build the swap and its engine.

        # C++ parity: resetEngine (defaultprobabilityhelpers.cpp:137-157, 195-217).
        """
        swap = self._make_swap()
        # Before set_term_structure there is no curve to price with. C++ sets an
        # engine with an empty handle; here the swap goes without an engine.
        if self._term_structure is not None:
            swap.set_pricing_engine(self._make_engine(self._term_structure))
        self._swap = swap
        self._swap_is_stale = False

    def _make_engine(
        self, probability: DefaultProbabilityTermStructure
    ) -> IsdaCdsEngine | MidPointCdsEngine:
        if self._model == PricingModel.ISDA:
            return IsdaCdsEngine(
                probability, self._recovery_rate, self._discount_curve, False,
                NumericalFix.Taylor, AccrualBias.HalfDayBias, ForwardsInCouponPeriod.Piecewise,
            )
        if self._model == PricingModel.Midpoint:
            return MidPointCdsEngine(probability, self._recovery_rate, self._discount_curve)
        qassert.fail(f"unknown CDS pricing model: {self._model}")

    def swap(self) -> CreditDefaultSwap | None:
        """The swap, ``None`` until a term structure is set."""
        if self._swap_is_stale:
            self._reset_engine()
        return self._swap

    def _recalculated_swap(self) -> CreditDefaultSwap:
        # The curve under construction may change without notifying the swap.
        swap = self.swap()
        if swap is None:
            qassert.fail("term structure not set")
        swap.recalculate()
        return swap


class SpreadCdsHelper(CdsHelper):
    """Spread-quoted CDS bootstrap helper.

    # C++ parity: defaultprobabilityhelpers.cpp:110-157.
    """

    def implied_quote(self) -> float:
        return self._recalculated_swap().fair_spread()

    def _make_swap(self) -> CreditDefaultSwap:
        return CreditDefaultSwap(
            ProtectionSide.Buyer, 100.0, 0.01, self._schedule, self._payment_convention,
            self._day_counter, self._settles_accrual, self._pays_at_default_time,
            self._protection_start, None, self._last_period_day_counter, self._rebates_accrual,
            self._evaluation_date,
        )


class UpfrontCdsHelper(CdsHelper):
    """Upfront-quoted CDS bootstrap helper; the upfront is a fraction of the notional.

    # C++ parity: defaultprobabilityhelpers.cpp:159-225.
    """

    def __init__(
        self,
        upfront: Quote | float,
        running_spread: float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        frequency: Frequency,
        payment_convention: BusinessDayConvention,
        rule: DateGeneration,
        day_counter: DayCounter,
        recovery_rate: float,
        discount_curve: YieldTermStructure,
        upfront_settlement_days: int = 3,
        settles_accrual: bool = True,
        pays_at_default_time: bool = True,
        start_date: Date | None = None,
        last_period_day_counter: DayCounter | None = None,
        rebates_accrual: bool = True,
        model: PricingModel = PricingModel.Midpoint,
    ) -> None:
        # The base constructor calls _initialize_dates, which needs these.
        self._upfront_settlement_days: int = upfront_settlement_days
        self._running_spread: float = running_spread
        super().__init__(
            upfront, tenor, settlement_days, calendar, frequency,
            payment_convention, rule, day_counter, recovery_rate,
            discount_curve, settles_accrual, pays_at_default_time,
            start_date, last_period_day_counter, rebates_accrual, model,
        )

    def _initialize_dates(self) -> None:
        super()._initialize_dates()
        self._upfront_date: Date = self._calendar.advance(
            self._evaluation_date, self._upfront_settlement_days, TimeUnit.Days,
            self._payment_convention,
        )

    def implied_quote(self) -> float:
        # The upfront may be paid on the evaluation date; it still counts.
        settings = ObservableSettings()
        saved = settings.include_todays_cash_flows
        settings.include_todays_cash_flows = True
        try:
            return self._recalculated_swap().fair_upfront()
        finally:
            settings.include_todays_cash_flows = saved

    def _make_swap(self) -> CreditDefaultSwap:
        return CreditDefaultSwap.with_upfront(
            ProtectionSide.Buyer, 100.0, 0.01, self._running_spread, self._schedule,
            self._payment_convention, self._day_counter, self._settles_accrual,
            self._pays_at_default_time, self._protection_start, self._upfront_date, None,
            self._last_period_day_counter, self._rebates_accrual, self._evaluation_date,
        )


__all__ = ["CdsHelper", "SpreadCdsHelper", "UpfrontCdsHelper"]
