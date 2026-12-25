"""Inflation bootstrap helpers — ZCIIS / YYIIS rate-helper wrappers.

# C++ parity: ql/termstructures/inflation/inflationhelpers.{hpp,cpp}
   (v1.42.1).

Two helpers:

- :class:`ZeroCouponInflationSwapHelper` — anchors a
  :class:`PiecewiseZeroInflationCurve` to the fair-rate quote of a
  synthetic zero-coupon inflation-indexed swap (ZCIIS).
- :class:`YearOnYearInflationSwapHelper` — same shape for YoY curves
  via a year-on-year inflation-indexed swap (YYIIS).

Both forward the bootstrap loop into ``ZeroCouponInflationSwap.fair_rate()`` /
``YearOnYearInflationSwap.fair_rate()`` once the curve is bound via
:meth:`set_term_structure`.

Design notes (PQuantLib-specific):

- The C++ helpers clone the index with a relinkable handle pointing at
  the curve being bootstrapped. The year-on-year helper does the same; the
  zero-coupon one installs the curve on the index it was given, with
  ``set_zero_inflation_term_structure``.
- The ``nominal_yts`` of the zero-coupon helper is forwarded to the
  ``DiscountingSwapEngine`` used inside the synthetic swap; if ``None``
  we build a flat-zero forward curve at 0% (matches the C++ default of
  ``FlatForward(0, NullCalendar(), 0.0, Continuous)``). The choice has
  no effect on the fair rate since equal discount factors on the two
  legs cancel. A year-on-year swap has several payments, so there the
  nominal curve does matter.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.inflation.cpi import InterpolationType, is_interpolated
from pquantlib.indexes.inflation.inflation_index import (
    YoYInflationIndex,
    ZeroInflationIndex,
    inflation_period,
)
from pquantlib.instruments.make_yoy_inflation_cap_floor import yoy_inflation_leg
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.year_on_year_inflation_swap import YearOnYearInflationSwap
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap_helper import (
    BootstrapHelper,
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
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit


class ZeroCouponInflationSwapHelper(BootstrapHelper[ZeroInflationTermStructure]):
    """Bootstrap helper for ZCIIS-anchored zero-inflation curves.

    # C++ parity: ``ZeroCouponInflationSwapHelper`` at
    # inflationhelpers.{hpp,cpp} (v1.42.1).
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
        nominal_yts: YieldTermStructureProtocol | None = None,
        observation_interpolation: InterpolationType = InterpolationType.Flat,
    ) -> None:
        super().__init__(quote)
        self._observation_lag: Period = observation_lag
        self._maturity: Date = maturity
        self._calendar: Calendar = calendar
        self._payment_convention: BusinessDayConvention = payment_convention
        self._day_counter: DayCounter = day_counter
        self._index: ZeroInflationIndex = index
        self._observation_interpolation: InterpolationType = observation_interpolation
        self._nominal_yts: YieldTermStructureProtocol | None = nominal_yts

        # # C++ parity inflationhelpers.cpp:112-132: pillar = fixingPeriod.first
        # # for the non-Linear (AsIndex/Flat) case.
        period_start, _ = inflation_period(
            maturity - observation_lag, index.frequency()
        )
        self._earliest_date = period_start
        self._latest_date = period_start
        self._pillar_date = period_start

        # Built on bind.
        self._swap: ZeroCouponInflationSwap | None = None
        # Subscribe to the index so a fixing-add invalidates the helper.
        index.register_with(self)

    # ---- BootstrapHelper hooks ---------------------------------------

    def set_term_structure(self, ts: ZeroInflationTermStructure) -> None:
        """Bind the bootstrapping curve to this helper.

        # C++ parity: ``ZeroCouponInflationSwapHelper::setTermStructure``
        # at inflationhelpers.cpp:197-206.
        # Builds the synthetic ZCIIS used by ``implied_quote()``.
        """
        super().set_term_structure(ts)
        # Install the curve on the index so its forecastFixing path uses it.
        self._index.set_zero_inflation_term_structure(ts)

        self._swap = ZeroCouponInflationSwap(
            type_=SwapType.Payer,
            nominal=1.0,
            start_date=ts.reference_date(),
            maturity=self._maturity,
            fix_calendar=self._calendar,
            fix_convention=self._payment_convention,
            day_counter=self._day_counter,
            fixed_rate=0.0,
            index=self._index,
            observation_lag=self._observation_lag,
            observation_interpolation=self._observation_interpolation,
        )
        # Wire a discounting swap engine on the supplied or flat-zero
        # nominal curve.  Equal discounts on the two legs cancel out so
        # the choice of nominal curve does not change the fair rate.
        nominal_curve: YieldTermStructureProtocol
        if self._nominal_yts is not None:
            nominal_curve = self._nominal_yts
        else:
            nominal_curve = FlatForward.from_rate(
                ts.reference_date(),
                0.0,
                self._day_counter,
                Compounding.Continuous,
            )
        self._swap.set_pricing_engine(DiscountingSwapEngine(nominal_curve))

    def implied_quote(self) -> float:
        """Synthetic ZCIIS fair rate given the bound curve.

        # C++ parity: ``impliedQuote`` at inflationhelpers.cpp:181-184 —
        # ``zciis_->deepUpdate(); return zciis_->fairRate();``.
        """
        qassert.require(self._swap is not None, "term structure not set")
        assert self._swap is not None
        # Invalidate the swap's NPV cache so it re-prices against the
        # mutated curve (curve mutates in place during bootstrap).
        self._swap.update()
        return self._swap.fair_rate()

    # ---- inspectors --------------------------------------------------

    def observation_lag(self) -> Period:
        return self._observation_lag

    def inflation_index(self) -> ZeroInflationIndex:
        return self._index

    def swap(self) -> ZeroCouponInflationSwap | None:
        return self._swap


class YearOnYearInflationSwapHelper(RelativeDateBootstrapHelper[YoYInflationTermStructure]):
    """Bootstrap helper for a year-on-year inflation-swap rate.

    Its quote is the fair rate of a swap with yearly payments, discounted on
    the nominal curve. The swap starts on ``start_date`` or, if there is none,
    on the evaluation date, which it then follows.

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
        super().__init__(quote, update_dates=start_date is None)
        self._observation_lag: Period = observation_lag
        self._start_date: Date | None = start_date
        self._maturity: Date = maturity
        self._calendar: Calendar = calendar
        self._payment_convention: BusinessDayConvention = payment_convention
        self._day_counter: DayCounter = day_counter
        self._index: YoYInflationIndex = index
        self._interpolation: InterpolationType = interpolation
        self._nominal_yts: YieldTermStructureProtocol = nominal_yts
        # The swap forecasts on a clone, so that the curve under construction
        # does not get into the caller's index.
        self._forecast_index: YoYInflationIndex = index.clone(None)

        interpolated = is_interpolated(interpolation, self._forecast_index)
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

        index.register_with(self)
        register = getattr(nominal_yts, "register_with", None)
        if register is not None:
            register(self)
        self._swap: YearOnYearInflationSwap | None = self._make_swap()
        self._eval_date_at_last_init = ObservableSettings().evaluation_date_or_today()

    def _set_pillar(
        self, interpolated: bool, pillar: PillarChoice, custom_pillar_date: Date | None
    ) -> None:
        frequency = self._index.frequency()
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

    def _make_swap(self) -> YearOnYearInflationSwap:
        """# C++ parity: ``initializeDates`` (inflationhelpers.cpp:310-335)."""
        start = self._start_date
        if start is None:
            start = ObservableSettings().evaluation_date_or_today()
        schedule = (
            MakeSchedule()
            .from_date(start)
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
            yoy_leg=yoy_inflation_leg(
                schedule,
                self._calendar,
                self._forecast_index,
                self._observation_lag,
                self._interpolation,
                notional=1.0,
                payment_day_counter=self._day_counter,
                payment_adjustment=self._payment_convention,
            ),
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
        self._forecast_index.set_yoy_inflation_term_structure(ts)

    def implied_quote(self) -> float:
        # the bootstrap changes the curve in place, without a notification
        swap = self.swap()
        swap.deep_update()
        return swap.fair_rate()

    # ---- inspectors --------------------------------------------------

    def observation_lag(self) -> Period:
        return self._observation_lag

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
