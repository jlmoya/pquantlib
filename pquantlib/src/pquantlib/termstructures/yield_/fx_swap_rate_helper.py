"""FxSwapRateHelper — bootstrap from FX swap forward points.

# C++ parity: ql/termstructures/yield/ratehelpers.{hpp,cpp} class FxSwapRateHelper.

Implied quote (forward FX point) is calculated from two discount curves:

    if isFxBaseCurrencyCollateralCurrency:
        return (ratio / collRatio - 1) * spot
    else:
        return (collRatio / ratio - 1) * spot

where ``ratio = d_ts(earliest) / d_ts(latest)`` and
``collRatio = d_coll(earliest) / d_coll(latest)``.

The dates follow the evaluation date, unless they are given
(:meth:`FxSwapRateHelper.from_dates`).
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.patterns.observer import observe
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap_helper import RelativeDateBootstrapHelper
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure, linked
from pquantlib.termstructures.yield_._helper_curves import link_curves
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.joint_calendar import JointCalendar, JointCalendarRule
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


class FxSwapRateHelper(RelativeDateBootstrapHelper[YieldTermStructureProtocol]):
    """Bootstrap from FX swap forward-point quote."""

    def __init__(
        self,
        fwd_point: Quote | float,
        spot_fx: Quote,
        tenor: Period,
        fixing_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        is_fx_base_currency_collateral_currency: bool,
        collateral_curve: YieldTermStructureProtocol,
        trading_calendar: Calendar | None = None,
        evaluation_date: Date | None = None,
        *,
        start_date: Date | None = None,
        end_date: Date | None = None,
    ) -> None:
        super().__init__(fwd_point, start_date is None, evaluation_date)
        self._start_date: Date | None = start_date
        self._end_date: Date | None = end_date
        self._spot: Quote = spot_fx
        self._tenor: Period = tenor
        self._fixing_days: int = fixing_days
        self._calendar: Calendar = calendar
        self._convention: BusinessDayConvention = convention
        self._eom: bool = end_of_month
        self._is_base_collateral: bool = is_fx_base_currency_collateral_currency
        self._discount = RelinkableYieldTermStructure()
        self._collateral_target: YieldTermStructureProtocol | None = None
        self._collateral: YieldTermStructureProtocol = collateral_curve
        self._trading_calendar: Calendar | None = trading_calendar
        if trading_calendar is not None:
            self._joint_calendar: Calendar = JointCalendar(
                [trading_calendar, calendar], JointCalendarRule.JoinHolidays,
            )
        else:
            self._joint_calendar = calendar
        observe(self, spot_fx)
        observe(self, collateral_curve)
        self._initialize_dates_at_construction()

    @classmethod
    def from_dates(
        cls,
        fwd_point: Quote | float,
        spot_fx: Quote,
        start_date: Date,
        end_date: Date,
        is_fx_base_currency_collateral_currency: bool,
        collateral_curve: YieldTermStructureProtocol,
    ) -> FxSwapRateHelper:
        """Helper for a swap between two given dates, which do not move with the evaluation date.

        # C++ parity: the constructor taking ``startDate`` and ``endDate`` (ratehelpers.cpp:793-806).
        """
        return cls(
            fwd_point,
            spot_fx,
            Period(0, TimeUnit.Days),
            0,
            NullCalendar(),
            BusinessDayConvention.Following,
            False,
            is_fx_base_currency_collateral_currency,
            collateral_curve,
            start_date=start_date,
            end_date=end_date,
        )

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        # C++ parity: ratehelpers.cpp:823-834 (v1.44.1). The discount link changes
        # before collateral is dereferenced, but only success sets the base helper.
        link_curves(ts, self._discount)
        collateral = linked(self._collateral)
        qassert.require(collateral is not None, "empty Handle cannot be dereferenced")
        # Keep this target until the next successful assignment. Pricing uses the live handle.
        self._collateral_target = (
            collateral.current_link() if isinstance(collateral, RelinkableYieldTermStructure) else collateral
        )
        super().set_term_structure(ts)

    def implied_quote(self) -> float:
        qassert.require(self._term_structure is not None, "term structure not set")
        qassert.require(linked(self._collateral) is not None, "collateral term structure not set")
        qassert.require(self._earliest_date is not None, "dates not initialized")
        qassert.require(self._latest_date is not None, "dates not initialized")
        assert self._earliest_date is not None
        assert self._latest_date is not None
        d1c = self._collateral.discount(self._earliest_date)
        d2c = self._collateral.discount(self._latest_date)
        coll_ratio = d1c / d2c
        d1 = self._discount.discount(self._earliest_date)
        d2 = self._discount.discount(self._latest_date)
        ratio = d1 / d2
        spot = self._spot.value()
        if self._is_base_collateral:
            return (ratio / coll_ratio - 1) * spot
        return (coll_ratio / ratio - 1) * spot

    def _initialize_dates(self) -> None:
        """# C++ parity: ``FxSwapRateHelper::initializeDates`` (ratehelpers.cpp:808-824)."""
        if self._start_date is not None and self._end_date is not None:
            earliest, latest = self._start_date, self._end_date
        else:
            earliest = self._calendar.advance(
                self._calendar.adjust(self._today()), self._fixing_days, TimeUnit.Days,
            )
            if self._trading_calendar is not None:
                # check if fx trade can be settled in US, if not, adjust it
                earliest = self._joint_calendar.adjust(earliest)
            latest = self._joint_calendar.advance(
                earliest, self._tenor.length, self._tenor.units,
                self._convention, self._eom,
            )
        self._earliest_date = earliest
        self._latest_date = latest
        self._maturity_date = latest
        self._latest_relevant_date = latest
        self._pillar_date = latest

    # --- inspectors ----------------------------------------------------------

    def spot(self) -> float:
        return self._spot.value()

    def tenor(self) -> Period:
        return self._tenor

    def fixing_days(self) -> int:
        return self._fixing_days

    def calendar(self) -> Calendar:
        return self._calendar

    def business_day_convention(self) -> BusinessDayConvention:
        return self._convention

    def end_of_month(self) -> bool:
        return self._eom

    def is_fx_base_currency_collateral_currency(self) -> bool:
        return self._is_base_collateral

    def trading_calendar(self) -> Calendar | None:
        return self._trading_calendar

    def adjustment_calendar(self) -> Calendar:
        return self._joint_calendar

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(FxSwapRateHelper, self, visitor):
            super().accept(visitor)
