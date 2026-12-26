"""IborCoupon + IborLeg — Libor-type coupon and its leg builder.

# C++ parity: ql/cashflows/iborcoupon.hpp + .cpp (v1.44.1).

Par vs indexed coupons is a property of the attached ``IborCouponPricer``
(C++ ``useIndexedCoupons_``). A pricer built without the flag takes it from
:class:`IborCoupon.Settings`, whose default is par coupons. The per-leg
override is ported too: :meth:`IborLeg.with_indexed_coupons` /
:meth:`IborLeg.with_at_par_coupons` thread the flag into the default
``BlackIborCouponPricer`` that :meth:`IborLeg.build` attaches, exactly as
C++ does (iborcoupon.cpp:322-327).

The period of the fixing, see :meth:`IborCoupon.fixing_period`, needs an
``IborCouponPricer``, because it depends on that flag.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from pquantlib import qassert
from pquantlib.cashflows import cash_flow_vectors as cfv
from pquantlib.cashflows.capped_floored_coupon import CappedFlooredIborCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, IborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor_index import IborIndex, check_spanning_time
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.singleton import Singleton
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.cashflows.coupon_pricer import FloatingRateCouponPricer
    from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
    from pquantlib.termstructures.protocols import IborIndexProtocol
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.period import Period
    from pquantlib.time.schedule import Schedule


class FixingPeriod(NamedTuple):
    """The dates and times behind the fixing of an Ibor coupon."""

    value_date: Date
    maturity_date: Date
    end_date: Date
    spanning_time: float
    spanning_time_index_maturity: float


class IborCoupon(FloatingRateCoupon):
    """Coupon paying a Libor-type index fixing.

    Inherits all behaviour from FloatingRateCoupon; the type narrows the
    index slot to ``IborIndexProtocol`` (strictly: the C++ ``IborIndex``).
    """

    def __init__(
        self,
        payment_date: Date,
        nominal: float,
        accrual_start_date: Date,
        accrual_end_date: Date,
        fixing_days: int | None,
        index: IborIndexProtocol,
        gearing: float = 1.0,
        spread: float = 0.0,
        ref_period_start: Date | None = None,
        ref_period_end: Date | None = None,
        day_counter: DayCounter | None = None,
        is_in_arrears: bool = False,
        ex_coupon_date: Date | None = None,
        fixing_convention: BusinessDayConvention = BusinessDayConvention.Preceding,
    ) -> None:
        super().__init__(
            payment_date,
            nominal,
            accrual_start_date,
            accrual_end_date,
            fixing_days,
            index,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            is_in_arrears,
            ex_coupon_date,
            fixing_convention,
        )
        # Cache the fixing date (C++ computes once in ctor).
        self._fixing_date_cached: Date = super().fixing_date()
        self._fixing_period: FixingPeriod | None = None

    class Settings(Singleton):
        """Whether pricers built from now on use par or indexed coupons, unless they are told.

        # C++ parity: ``IborCoupon::Settings`` (ql/cashflows/iborcoupon.hpp:107-134).
        """

        def __init__(self) -> None:
            if not hasattr(self, "_using_at_par_coupons"):
                self._using_at_par_coupons: bool = True

        def create_at_par_coupons(self) -> None:
            self._using_at_par_coupons = True

        def create_indexed_coupons(self) -> None:
            self._using_at_par_coupons = False

        def using_at_par_coupons(self) -> bool:
            return self._using_at_par_coupons

    def ibor_index(self) -> IborIndexProtocol:
        """Narrowed accessor returning the IborIndexProtocol-typed index.

        C++ parity: ql/cashflows/iborcoupon.hpp:59 ``iborIndex() const``.
        """
        # Already narrowed at construction via the typed parameter.
        return self._index  # type: ignore[return-value]

    def fixing_date(self) -> Date:
        """Return the cached fixing date (computed once at construction).

        C++ parity: ql/cashflows/iborcoupon.cpp:89-91.
        """
        return self._fixing_date_cached

    # --- set by the pricer -------------------------------------------------

    def fixing_period(self) -> FixingPeriod:
        """The dates and times behind the fixing.

        They come from the first pricer that asks for them, usually the one of this coupon, and stay until the
        coupon is given a pricer.

        # C++ parity: ``IborCoupon::initializeCachedData`` (iborcoupon.cpp:57-61) and
        # ``IborCouponPricer::initializeCachedData`` (couponpricer.cpp:56-94).
        """
        if self._fixing_period is None:
            pricer = self.pricer()
            if not isinstance(pricer, IborCouponPricer):
                raise LibraryException("IborCoupon: pricer not set or not derived from IborCouponPricer")
            return self.fixing_period_with(pricer.uses_indexed_coupons())
        return self._fixing_period

    def fixing_period_with(self, indexed: bool) -> FixingPeriod:
        """What :meth:`fixing_period` gives, for a pricer that is not the one of this coupon.

        ``indexed`` only matters if no pricer has asked before.
        """
        if self._fixing_period is not None:
            return self._fixing_period
        index = self.ibor_index()
        calendar, day_counter = index.fixing_calendar(), index.day_counter()
        value_date = calendar.advance(self._fixing_date_cached, index.fixing_days(), TimeUnit.Days)
        maturity_date = index.maturity_date(value_date)
        end_date = maturity_date
        if not indexed and not self.is_in_arrears():
            # par coupon: back by the fixing days of the coupon, forward by those of the index
            next_fixing_date = calendar.advance(self.accrual_end_date(), -self.fixing_days(), TimeUnit.Days)
            end_date = max(calendar.advance(next_fixing_date, index.fixing_days(), TimeUnit.Days), value_date + 1)
        spanning_time = day_counter.year_fraction(value_date, end_date)
        check_spanning_time(spanning_time, value_date, end_date, day_counter)
        self._fixing_period = FixingPeriod(
            value_date, maturity_date, end_date, spanning_time, day_counter.year_fraction(value_date, maturity_date)
        )
        return self._fixing_period

    def set_pricer(self, pricer: FloatingRateCouponPricer | None) -> None:
        self._fixing_period = None
        super().set_pricer(pricer)

    def fixing_value_date(self) -> Date:
        """Start of the period of the index fixing."""
        return self.fixing_period().value_date

    def fixing_maturity_date(self) -> Date:
        """End of the period of the index fixing."""
        return self.fixing_period().maturity_date

    def fixing_end_date(self) -> Date:
        """End of the period of the forecast. With par coupons it is near the end of the accrual period."""
        return self.fixing_period().end_date

    def spanning_time(self) -> float:
        """The period of the forecast as a year fraction."""
        return self.fixing_period().spanning_time

    def spanning_time_index_maturity(self) -> float:
        """The period of the index fixing as a year fraction."""
        return self.fixing_period().spanning_time_index_maturity

    # --- fixing -----------------------------------------------------------

    def has_fixed(self) -> bool:
        """Whether the fixing of this coupon is a stored one and not a forecast.

        # C++ parity: ``IborCoupon::hasFixed`` (iborcoupon.cpp:93-108).
        """
        settings = ObservableSettings()
        today = settings.evaluation_date_or_today()
        if self._fixing_date_cached != today:
            return self._fixing_date_cached < today
        if settings.enforces_todays_historic_fixings:
            return True
        idx = self._index
        return isinstance(idx, IborIndex) and idx.has_historical_fixing(self._fixing_date_cached)

    def index_fixing(self) -> float:
        """The stored fixing if this coupon has fixed, otherwise the forecast.

        The forecast spans ``fixing_value_date`` to ``fixing_end_date``: with par coupons that is not the period the
        index itself would use.

        # C++ parity: ``IborCoupon::indexFixing`` (iborcoupon.cpp:110-128).
        """
        idx = self.ibor_index()
        fixing_date = self._fixing_date_cached
        if not isinstance(idx, IborIndex):
            # an index that only promises what the protocol does
            return idx.fixing(fixing_date)

        period = self.fixing_period()  # as in C++, there is no fixing without a pricer
        if self.has_fixed():
            stored = idx.past_fixing(fixing_date)
            if stored is None:
                qassert.fail(f"Missing {idx.name()} fixing for {fixing_date}")
            return stored

        # C++ IborIndex::forecastFixing(d1, d2, t) — iborindex.hpp:140-148.
        curve = idx.forecast_term_structure()
        qassert.require(linked(curve) is not None, f"null term structure set to this instance of {idx.name()}")
        assert curve is not None
        return (curve.discount(period.value_date) / curve.discount(period.end_date) - 1.0) / period.spanning_time

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(IborCoupon, self, visitor):
            super().accept(visitor)


class IborLeg:
    """Chained builder for a sequence of capped/floored Ibor coupons.

    # C++ parity: ``IborLeg`` (iborcoupon.hpp:134-183, .cpp:156-295).

    Every C++ ``withXxx`` setter is present as ``with_xxx`` and returns
    ``self``; C++'s ``operator Leg()`` is :meth:`build`.
    """

    def __init__(self, schedule: Schedule, index: IborIndexProtocol) -> None:
        self._schedule: Schedule = schedule
        self._index: IborIndexProtocol = index
        self._notionals: list[float] = []
        self._payment_day_counter: DayCounter | None = None
        self._payment_adjustment: BusinessDayConvention = BusinessDayConvention.Following
        self._payment_lag: int = 0
        self._payment_calendar: Calendar | None = None
        self._fixing_days: list[int] = []
        self._gearings: list[float] = []
        self._spreads: list[float] = []
        self._caps: list[float | None] = []
        self._floors: list[float | None] = []
        self._in_arrears: bool = False
        self._zero_payments: bool = False
        self._fixing_convention: BusinessDayConvention = BusinessDayConvention.Preceding
        self._ex_coupon_period: Period | None = None
        self._ex_coupon_calendar: Calendar | None = None
        self._ex_coupon_adjustment: BusinessDayConvention = BusinessDayConvention.Unadjusted
        self._ex_coupon_end_of_month: bool = False
        self._use_indexed_coupons: bool | None = None
        self._stub_index_selection: StubIndexSelection | None = None

    # --- chained setters -----------------------------------------------

    def with_notionals(self, notionals: float | Sequence[float]) -> IborLeg:
        """# C++ parity: ``withNotionals`` (.cpp:167-175)."""
        self._notionals = cfv.as_float_list(notionals)
        return self

    def with_payment_day_counter(self, day_counter: DayCounter) -> IborLeg:
        """# C++ parity: ``withPaymentDayCounter`` (.cpp:177-180)."""
        self._payment_day_counter = day_counter
        return self

    def with_payment_adjustment(self, convention: BusinessDayConvention) -> IborLeg:
        """# C++ parity: ``withPaymentAdjustment`` (.cpp:182-185)."""
        self._payment_adjustment = convention
        return self

    def with_payment_lag(self, lag: int) -> IborLeg:
        """# C++ parity: ``withPaymentLag`` (.cpp:187-190)."""
        self._payment_lag = lag
        return self

    def with_payment_calendar(self, calendar: Calendar) -> IborLeg:
        """# C++ parity: ``withPaymentCalendar`` (.cpp:192-195)."""
        self._payment_calendar = calendar
        return self

    def with_fixing_days(self, fixing_days: int | Sequence[int] | None) -> IborLeg:
        """# C++ parity: ``withFixingDays`` (.cpp:197-205)."""
        self._fixing_days = cfv.as_int_list(fixing_days)
        return self

    def with_gearings(self, gearings: float | Sequence[float]) -> IborLeg:
        """# C++ parity: ``withGearings`` (.cpp:207-215)."""
        self._gearings = cfv.as_float_list(gearings)
        return self

    def with_spreads(self, spreads: float | Sequence[float]) -> IborLeg:
        """# C++ parity: ``withSpreads`` (.cpp:217-225)."""
        self._spreads = cfv.as_float_list(spreads)
        return self

    def with_caps(self, caps: float | Sequence[float | None]) -> IborLeg:
        """# C++ parity: ``withCaps`` (.cpp:227-235)."""
        self._caps = cfv.as_optional_list(caps)
        return self

    def with_floors(self, floors: float | Sequence[float | None]) -> IborLeg:
        """# C++ parity: ``withFloors`` (.cpp:237-245)."""
        self._floors = cfv.as_optional_list(floors)
        return self

    def in_arrears(self, flag: bool = True) -> IborLeg:
        """# C++ parity: ``inArrears`` (.cpp:247-250)."""
        self._in_arrears = flag
        return self

    def with_zero_payments(self, flag: bool = True) -> IborLeg:
        """# C++ parity: ``withZeroPayments`` (.cpp:252-255).

        All coupons then pay on the leg's final payment date.
        """
        self._zero_payments = flag
        return self

    def with_ex_coupon_period(
        self,
        period: Period,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool = False,
    ) -> IborLeg:
        """# C++ parity: ``withExCouponPeriod`` (.cpp:257-266)."""
        self._ex_coupon_period = period
        self._ex_coupon_calendar = calendar
        self._ex_coupon_adjustment = convention
        self._ex_coupon_end_of_month = end_of_month
        return self

    def with_fixing_convention(self, convention: BusinessDayConvention) -> IborLeg:
        """# C++ parity: ``withFixingConvention`` (.cpp:268-271)."""
        self._fixing_convention = convention
        return self

    def with_indexed_coupons(self, flag: bool | None = True) -> IborLeg:
        """# C++ parity: ``withIndexedCoupons`` (.cpp:273-276).

        ``None`` restores "follow the library default" (C++ ``ext::nullopt``).
        The flag reaches the default ``BlackIborCouponPricer`` attached by
        :meth:`build`; it has no effect on a leg that carries caps, floors or
        in-arrears fixing, because C++ attaches no default pricer there.
        """
        self._use_indexed_coupons = flag
        return self

    def with_at_par_coupons(self, flag: bool = True) -> IborLeg:
        """# C++ parity: ``withAtParCoupons`` (.cpp:278-281) — the negation."""
        self._use_indexed_coupons = not flag
        return self

    def with_stub_index_selection(self, selection: StubIndexSelection) -> IborLeg:
        """The indices that the periods fix on which the schedule marks as irregular.

        It needs indexed coupons, no caps or floors and no fixing in arrears.

        # C++ parity: ``withStubIndexSelection`` (.cpp:279-282).
        """
        self._stub_index_selection = selection
        return self

    # --- operator Leg() -------------------------------------------------

    def _make_coupon(self, spec: cfv.FloatingCouponSpec) -> CashFlow:
        day_counter = (
            self._payment_day_counter
            if self._payment_day_counter is not None
            else self._index.day_counter()
        )
        if spec.cap is None and spec.floor is None:
            return IborCoupon(
                spec.payment_date,
                spec.nominal,
                spec.accrual_start_date,
                spec.accrual_end_date,
                spec.fixing_days,
                self._index,
                spec.gearing,
                spec.spread,
                spec.ref_period_start,
                spec.ref_period_end,
                day_counter,
                self._in_arrears,
                spec.ex_coupon_date,
                self._fixing_convention,
            )
        return CappedFlooredIborCoupon(
            spec.payment_date,
            spec.nominal,
            spec.accrual_start_date,
            spec.accrual_end_date,
            spec.fixing_days,
            self._index,
            spec.gearing,
            spec.spread,
            spec.cap,
            spec.floor,
            spec.ref_period_start,
            spec.ref_period_end,
            day_counter,
            self._in_arrears,
            spec.ex_coupon_date,
            self._fixing_convention,
        )

    def _apply_stub_index_selection(self, leg: list[CashFlow], selection: StubIndexSelection) -> None:
        """Replace the coupons of irregular periods; one with a null gearing is a fixed coupon and stays.

        # C++ parity: iborcoupon.cpp:293-320.
        """
        from pquantlib.cashflows.stub_ibor_coupon import StubIborCoupon  # noqa: PLC0415

        qassert.require(
            not self._caps and not self._floors,
            "stub index conventions are not supported for capped/floored Ibor legs",
        )
        qassert.require(
            not self._in_arrears, "stub index conventions are not supported for in-arrears Ibor legs"
        )
        indexed = self._use_indexed_coupons
        if indexed is None:
            indexed = not IborCoupon.Settings().using_at_par_coupons()
        qassert.require(indexed, "stub index conventions require indexed coupons")
        qassert.require(
            self._schedule.has_is_regular(),
            "schedule does not provide regularity information for stub index selection",
        )
        for i, coupon in enumerate(leg):
            if self._schedule.is_regular_at(i + 1) or not isinstance(coupon, IborCoupon):
                continue
            leg[i] = StubIborCoupon(
                coupon.date(),
                coupon.nominal(),
                coupon.accrual_start_date(),
                coupon.accrual_end_date(),
                coupon.fixing_days(),
                selection,
                coupon.gearing(),
                coupon.spread(),
                coupon.reference_period_start(),
                coupon.reference_period_end(),
                coupon.day_counter(),
                coupon.is_in_arrears(),
                coupon.ex_coupon_date(),
                coupon.fixing_convention(),
            )

    def build(self) -> list[CashFlow]:
        """Build the leg.

        # C++ parity: ``IborLeg::operator Leg()`` (.cpp:284-331).

        As in C++, a default ``BlackIborCouponPricer`` is attached only when
        the leg has no caps, no floors and is not in arrears — the cases where
        the plain par-coupon forecast is the whole answer.
        """
        leg = cfv.floating_leg(
            self._schedule,
            self._notionals,
            self._index.fixing_days(),
            self._payment_day_counter,
            self._payment_adjustment,
            self._fixing_days,
            self._gearings,
            self._spreads,
            self._caps,
            self._floors,
            self._in_arrears,
            self._zero_payments,
            self._make_coupon,
            payment_lag=self._payment_lag,
            payment_calendar=self._payment_calendar,
            ex_coupon_period=self._ex_coupon_period,
            ex_coupon_calendar=self._ex_coupon_calendar,
            ex_coupon_adjustment=self._ex_coupon_adjustment,
            ex_coupon_end_of_month=self._ex_coupon_end_of_month,
        )
        if self._stub_index_selection is not None and not self._stub_index_selection.empty():
            self._apply_stub_index_selection(leg, self._stub_index_selection)
        if not self._caps and not self._floors and not self._in_arrears:
            set_coupon_pricer(
                leg,
                BlackIborCouponPricer(
                    None, use_indexed_coupons=self._use_indexed_coupons
                ),
            )
        return leg


__all__ = ["IborCoupon", "IborLeg"]
