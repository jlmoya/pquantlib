"""Inflation bootstrap helpers — ZCIIS / YYIIS rate-helper wrappers.

# C++ parity: ql/termstructures/inflation/inflationhelpers.{hpp,cpp} (v1.43).

- :class:`ZeroCouponInflationSwapHelper` anchors a
  :class:`PiecewiseZeroInflationCurve` to the fair rate of a zero-coupon
  inflation swap.
- :class:`YearOnYearInflationSwapHelper` does the same for a
  :class:`PiecewiseYoYInflationCurve` and a year-on-year inflation swap.

The swap starts on ``start_date`` or, if there is none, on the evaluation date,
which it then follows. It forecasts on a clone of the index, so that the curve
under construction does not get into the caller's index.
"""

from __future__ import annotations

from abc import ABC

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.inflation.cpi import InterpolationType, is_interpolated
from pquantlib.indexes.inflation.inflation_index import (
    InflationIndex,
    YoYInflationIndex,
    ZeroInflationIndex,
    inflation_period,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.year_on_year_inflation_swap import YearOnYearInflationSwap
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observer
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap_helper import (
    PillarChoice,
    RelativeDateBootstrapHelper,
)
from pquantlib.termstructures.inflation.yoy_inflation_term_structure import (
    YoYInflationTermStructure,
)
from pquantlib.termstructures.inflation.zero_inflation_term_structure import (
    ZeroInflationTermStructure,
)
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit


def _register(curve: YieldTermStructureProtocol, observer: Observer) -> None:
    register = getattr(curve, "register_with", None)
    if register is not None:
        register(observer)


class _InflationSwapHelper[TS](RelativeDateBootstrapHelper[TS], ABC):
    """The dates of a helper that observes an index at the end of its swap."""

    def __init__(
        self,
        quote: Quote | float,
        observation_lag: Period,
        start_date: Date | None,
        maturity: Date,
        index: InflationIndex,
        interpolated: bool,
        pillar: PillarChoice,
        custom_pillar_date: Date | None,
    ) -> None:
        super().__init__(quote, update_dates=start_date is None)
        self._observation_lag: Period = observation_lag
        self._start_date: Date | None = start_date
        self._maturity: Date = maturity
        self._index_frequency: Frequency = index.frequency()
        self._set_pillar(interpolated, pillar, custom_pillar_date)

        if interpolated:
            # assuming the start day is spot
            index_period = Period.from_frequency(index.frequency())
            qassert.require(
                observation_lag - index_period >= index.availability_lag(),
                f"inconsistency between swap observation lag {observation_lag}, "
                f"index period {index_period} and index availability "
                f"{index.availability_lag()}: need (obsLag-index period) >= availLag",
            )

    def _set_pillar(
        self, interpolated: bool, pillar: PillarChoice, custom_pillar_date: Date | None
    ) -> None:
        frequency = self._index_frequency
        period_start, period_end = inflation_period(
            self._maturity - self._observation_lag, frequency
        )
        self._earliest_date = period_start
        if not interpolated:
            # Only one node matters, so there is only one possible pillar.
            self._latest_date = period_start
            return

        self._latest_date = period_end + 1
        if pillar == PillarChoice.MaturityDate:
            self._pillar_date = self._latest_date
        elif pillar == PillarChoice.LastRelevantDate:
            # The node with the larger interpolation weight. It is chosen by the
            # start date, so that all helpers with the same one choose alike.
            weight_date = self._start_date if self._start_date is not None else self._maturity
            start, end = inflation_period(weight_date, frequency)
            if (weight_date - start) / (end + 1 - start) <= 0.5:
                self._pillar_date = period_start
        elif pillar == PillarChoice.CustomDate:
            qassert.require(custom_pillar_date is not None, "custom pillar date not given")
            assert custom_pillar_date is not None
            qassert.require(
                custom_pillar_date >= self._earliest_date,
                f"pillar date ({custom_pillar_date}) must be later than or equal to "
                f"the instrument's earliest date ({self._earliest_date})",
            )
            qassert.require(
                custom_pillar_date <= self._latest_date,
                f"pillar date ({custom_pillar_date}) must be before or equal to "
                f"the instrument's latest relevant date ({self._latest_date})",
            )
            self._pillar_date = custom_pillar_date
        else:
            qassert.fail(f"unknown Pillar::Choice({pillar})")

    def _swap_start(self) -> Date:
        if self._start_date is not None:
            return self._start_date
        return ObservableSettings().evaluation_date_or_today()

    def observation_lag(self) -> Period:
        return self._observation_lag


class ZeroCouponInflationSwapHelper(_InflationSwapHelper[ZeroInflationTermStructure]):
    """Bootstrap helper for a zero-coupon inflation-swap rate.

    # C++ parity: ``ZeroCouponInflationSwapHelper`` (inflationhelpers.{hpp,cpp}).
    # The C++ overload with a start and an end date is ``start_date`` and
    # ``maturity`` here. ``nominal_yts`` is deprecated, as there: any curve
    # gives the same fair rate, since both legs pay on the same date.
    """

    def __init__(
        self,
        quote: Quote | float,
        observation_lag: Period,
        maturity: Date,
        calendar: Calendar,
        payment_convention: BusinessDayConvention,
        day_counter: DayCounter,
        index: ZeroInflationIndex,
        observation_interpolation: InterpolationType,
        pillar: PillarChoice = PillarChoice.LastRelevantDate,
        custom_pillar_date: Date | None = None,
        *,
        start_date: Date | None = None,
        nominal_yts: YieldTermStructureProtocol | None = None,
    ) -> None:
        super().__init__(
            quote,
            observation_lag,
            start_date,
            maturity,
            index,
            is_interpolated(observation_interpolation),
            pillar,
            custom_pillar_date,
        )
        self._calendar: Calendar = calendar
        self._payment_convention: BusinessDayConvention = payment_convention
        self._day_counter: DayCounter = day_counter
        self._index: ZeroInflationIndex = index
        self._observation_interpolation: InterpolationType = observation_interpolation
        self._nominal_yts: YieldTermStructureProtocol = (
            nominal_yts
            if nominal_yts is not None
            else FlatForward.from_rate(None, 0.0, day_counter, settlement_days=0, calendar=NullCalendar())
        )
        self._forecast_index: ZeroInflationIndex = index.clone(None)

        self._forecast_index.register_with(self)
        _register(self._nominal_yts, self)
        self._swap: ZeroCouponInflationSwap | None = self._make_swap()
        self._eval_date_at_last_init = ObservableSettings().evaluation_date_or_today()

    def _make_swap(self) -> ZeroCouponInflationSwap:
        """# C++ parity: ``initializeDates`` (inflationhelpers.cpp:186-196)."""
        swap = ZeroCouponInflationSwap(
            type_=SwapType.Payer,
            nominal=1.0,
            start_date=self._swap_start(),
            maturity=self._maturity,
            fix_calendar=self._calendar,
            fix_convention=self._payment_convention,
            day_counter=self._day_counter,
            fixed_rate=0.0,
            index=self._forecast_index,
            observation_lag=self._observation_lag,
            observation_interpolation=self._observation_interpolation,
        )
        # The inflation-related work is done by the coupons.
        swap.set_pricing_engine(DiscountingSwapEngine(self._nominal_yts))
        return swap

    # ---- BootstrapHelper hooks ---------------------------------------

    def _initialize_dates(self) -> None:
        self._swap = None  # on demand, for the reason given in the other helper

    def set_term_structure(self, ts: ZeroInflationTermStructure) -> None:
        super().set_term_structure(ts)
        self._forecast_index.set_zero_inflation_term_structure(ts, follow=False)

    def implied_quote(self) -> float:
        # the bootstrap changes the curve in place, without a notification
        swap = self.swap()
        swap.deep_update()
        return swap.fair_rate()

    # ---- inspectors --------------------------------------------------

    def inflation_index(self) -> ZeroInflationIndex:
        return self._index

    def swap(self) -> ZeroCouponInflationSwap:
        if self._swap is None:
            self._swap = self._make_swap()
        return self._swap


class YearOnYearInflationSwapHelper(_InflationSwapHelper[YoYInflationTermStructure]):
    """Bootstrap helper for a year-on-year inflation-swap rate.

    Its quote is the fair rate of a swap with yearly payments, discounted on
    the nominal curve.

    # C++ parity: ``YearOnYearInflationSwapHelper`` (inflationhelpers.{hpp,cpp}).
    # The C++ overload with a start and an end date is ``start_date`` and
    # ``maturity`` here.
    """

    def __init__(
        self,
        quote: Quote | float,
        observation_lag: Period,
        maturity: Date,
        calendar: Calendar,
        payment_convention: BusinessDayConvention,
        day_counter: DayCounter,
        index: YoYInflationIndex,
        interpolation: InterpolationType,
        nominal_yts: YieldTermStructureProtocol,
        pillar: PillarChoice = PillarChoice.LastRelevantDate,
        custom_pillar_date: Date | None = None,
        *,
        start_date: Date | None = None,
    ) -> None:
        super().__init__(
            quote,
            observation_lag,
            start_date,
            maturity,
            index,
            is_interpolated(interpolation, index.clone(None)),
            pillar,
            custom_pillar_date,
        )
        self._calendar: Calendar = calendar
        self._payment_convention: BusinessDayConvention = payment_convention
        self._day_counter: DayCounter = day_counter
        self._index: YoYInflationIndex = index
        self._interpolation: InterpolationType = interpolation
        self._nominal_yts: YieldTermStructureProtocol = nominal_yts
        self._forecast_index: YoYInflationIndex = index.clone(None)

        self._forecast_index.register_with(self)
        _register(nominal_yts, self)
        self._swap: YearOnYearInflationSwap | None = self._make_swap()
        self._eval_date_at_last_init = ObservableSettings().evaluation_date_or_today()

    def _make_swap(self) -> YearOnYearInflationSwap:
        """# C++ parity: ``initializeDates`` (inflationhelpers.cpp:310-335)."""
        schedule = (
            MakeSchedule()
            .from_date(self._swap_start())
            .to(self._maturity)
            .with_tenor(Period(1, TimeUnit.Years))
            .with_convention(BusinessDayConvention.Unadjusted)
            .with_calendar(self._calendar)
            .backwards()
            .build()
        )
        swap = YearOnYearInflationSwap(
            type_=SwapType.Payer,
            nominal=1.0,
            fixed_schedule=schedule,
            fixed_rate=0.0,
            fixed_day_count=self._day_counter,
            yoy_schedule=schedule,
            yoy_index=self._forecast_index,
            observation_lag=self._observation_lag,
            interpolation=self._interpolation,
            spread=0.0,
            yoy_day_count=self._day_counter,
            payment_calendar=self._calendar,
            payment_convention=self._payment_convention,
        )
        # The inflation-related work is done by the coupons.
        swap.set_pricing_engine(DiscountingSwapEngine(self._nominal_yts))
        return swap

    # ---- BootstrapHelper hooks ---------------------------------------

    def _initialize_dates(self) -> None:
        # C++ builds the new swap here and throws if the evaluation date has
        # passed the maturity. In this port that would also happen to helpers
        # nobody uses any more: they and their curve refer to each other and
        # live until the garbage collector finds them. So build it on demand.
        self._swap = None

    def set_term_structure(self, ts: YoYInflationTermStructure) -> None:
        super().set_term_structure(ts)
        self._forecast_index.set_yoy_inflation_term_structure(ts, follow=False)

    def implied_quote(self) -> float:
        # the bootstrap changes the curve in place, without a notification
        swap = self.swap()
        swap.deep_update()
        return swap.fair_rate()

    # ---- inspectors --------------------------------------------------

    def inflation_index(self) -> YoYInflationIndex:
        return self._index

    def swap(self) -> YearOnYearInflationSwap:
        if self._swap is None:
            self._swap = self._make_swap()
        return self._swap


__all__ = [
    "YearOnYearInflationSwapHelper",
    "ZeroCouponInflationSwapHelper",
]
