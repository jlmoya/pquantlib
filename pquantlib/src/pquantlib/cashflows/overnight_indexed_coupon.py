"""OvernightIndexedCoupon + OvernightLeg — overnight coupon and its leg builder.

# C++ parity: ql/cashflows/overnightindexedcoupon.hpp + .cpp (v1.43).

The coupon owns the schedule: the dates each overnight fixing is observed on
(``fixing_dates``), the dates it is a deposit rate for (``value_dates``) and the
dates it earns interest over (``interest_dates``, weighed by ``dt``). Lookback,
lockout, observation shift and telescopic value dates are all changes to those
dates. The rate itself comes from the pricers in
``overnight_indexed_coupon_pricer``; the averaging method picks the default one.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows import cash_flow_vectors as cfv
from pquantlib.cashflows.capped_floored_coupon import CappedFlooredOvernightIndexedCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.overnight_indexed_coupon_pricer import (
    ArithmeticAveragedOvernightIndexedCouponPricer,
    CompoundingOvernightIndexedCouponPricer,
    OvernightIndexedCouponPricer,
)
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.closeness import close_enough
from pquantlib.math.rounding import ClosestRounding
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.termstructures.protocols import OvernightIndexProtocol
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.period import Period
    from pquantlib.time.schedule import Schedule


class OvernightIndexedCoupon(FloatingRateCoupon):
    """Coupon paying daily overnight rates, compounded or averaged, over [start, end].

    - ``lookback_days``: business days between a fixing and the day it applies
      to; ``None`` takes the index's own fixing days.
    - ``lockout_days``: the last fixings of the period repeat the one before.
    - ``apply_observation_shift``: weigh each fixing by the days around its
      value date, and not by those around the date it applies to.
    - ``telescopic_value_dates``: build only the dates around both ends of the
      period. The dates depend on the evaluation date: once that has moved more
      than seven business days past the first ones, the coupon must be rebuilt.
    - ``compound_spread_daily``: add the spread to each fixing.
    - ``rounding_precision``: decimals the rate is rounded to in ``amount``.
    - ``rate_computation_start_date`` / ``rate_computation_end_date``: the window
      the fixings are taken from, by default the accrual period.

    # C++ parity: overnightindexedcoupon.cpp:52-265.
    """

    def __init__(
        self,
        payment_date: Date,
        nominal: float,
        accrual_start_date: Date,
        accrual_end_date: Date,
        overnight_index: OvernightIndexProtocol,
        gearing: float = 1.0,
        spread: float = 0.0,
        ref_period_start: Date | None = None,
        ref_period_end: Date | None = None,
        day_counter: DayCounter | None = None,
        telescopic_value_dates: bool = False,
        averaging_method: RateAveraging = RateAveraging.Compound,
        lookback_days: int | None = None,
        lockout_days: int = 0,
        apply_observation_shift: bool = False,
        compound_spread_daily: bool = False,
        rate_computation_start_date: Date | None = None,
        rate_computation_end_date: Date | None = None,
        ex_coupon_date: Date | None = None,
        rounding_precision: int | None = None,
    ) -> None:
        # C++ takes a Natural here, which cannot be negative.
        qassert.require(
            lookback_days is None or lookback_days >= 0, f"negative lookback days ({lookback_days})"
        )
        index_fixing_days = overnight_index.fixing_days()
        super().__init__(
            payment_date,
            nominal,
            accrual_start_date,
            accrual_end_date,
            index_fixing_days if lookback_days is None else lookback_days,
            overnight_index,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            False,  # is_in_arrears
            ex_coupon_date,
        )
        self._averaging_method: RateAveraging = averaging_method
        self._lockout_days: int = lockout_days
        self._apply_observation_shift: bool = apply_observation_shift
        self._compound_spread_daily: bool = compound_spread_daily
        self._rounding_precision: int | None = rounding_precision

        qassert.require(accrual_start_date < accrual_end_date, "startDate must be less than endDate")
        qassert.require(
            payment_date >= accrual_end_date, "Payment date cannot be earlier than accrual end date"
        )
        self._rate_computation_start_date: Date = (
            accrual_start_date if rate_computation_start_date is None else rate_computation_start_date
        )
        self._rate_computation_end_date: Date = (
            accrual_end_date if rate_computation_end_date is None else rate_computation_end_date
        )
        qassert.require(
            self.can_apply_telescopic_formula() or not telescopic_value_dates,
            "Telescopic formula cannot be applied for a coupon with lookback.",
        )

        value_dates = self._make_value_dates(telescopic_value_dates)
        qassert.require(len(value_dates) >= 2, "degenerate schedule")
        self._n: int = len(value_dates) - 1
        self._interest_dates: list[Date] = [
            self._rate_computation_start_date,
            *value_dates[1:-1],
            self._rate_computation_end_date,
        ]
        self._fixing_dates: list[Date]
        self._value_dates: list[Date]
        self._fixing_dates, self._value_dates = self._observe(value_dates)
        if lockout_days != 0:
            qassert.require(
                0 < lockout_days < self._n,
                "Lockout period cannot be negative or exceed the number of fixing days.",
            )
            lockout_date = self._fixing_dates[self._n - 1 - lockout_days]
            self._fixing_dates[-lockout_days:] = [lockout_date] * lockout_days

        # C++ compares the constructor argument, whose "not given" is a large
        # number, so a shift without a lookback also weighs by the value dates.
        shifted = apply_observation_shift and lookback_days != 0
        accrual_dates = self._value_dates if shifted else self._interest_dates
        dc = overnight_index.day_counter()
        self._dt: list[float] = [dc.year_fraction(d1, d2) for d1, d2 in pairwise(accrual_dates)]

        if averaging_method == RateAveraging.Simple:
            qassert.require(
                self._fixing_days == index_fixing_days
                and not apply_observation_shift
                and lockout_days == 0,
                "Cannot price an overnight coupon with simple averaging with lookback or lockout.",
            )
            self.set_pricer(ArithmeticAveragedOvernightIndexedCouponPricer(by_approx=telescopic_value_dates))
        else:
            self.set_pricer(CompoundingOvernightIndexedCouponPricer())

    def _make_value_dates(self, telescopic: bool) -> list[Date]:
        """Business days covering the rate computation period, or the ends of it.

        # C++ parity: overnightindexedcoupon.cpp:101-157.
        """
        start = self._rate_computation_start_date
        end = self._rate_computation_end_date
        calendar = self._index.fixing_calendar()
        first = calendar.adjust(start, BusinessDayConvention.Preceding)
        last = calendar.adjust(end, BusinessDayConvention.Following)
        if not telescopic:
            return list(calendar.business_day_list(first, last))

        # The front stub reaches seven business days past the evaluation date.
        today = ObservableSettings().evaluation_date_or_today()
        front_end = min(calendar.advance(max(start, today), 7, TimeUnit.Days), end)
        value_dates = list(
            calendar.business_day_list(first, calendar.adjust(front_end, BusinessDayConvention.Following))
        )
        # The back stub has to cover the lockout period.
        back_start = calendar.advance(end, -max(self._lockout_days, 1), TimeUnit.Days)
        d = max(back_start, calendar.advance(value_dates[-1], 1, TimeUnit.Days))
        while d <= last:
            value_dates.append(d)
            d = calendar.advance(d, 1, TimeUnit.Days)
        return value_dates

    def _observe(self, value_dates: list[Date]) -> tuple[list[Date], list[Date]]:
        """Fixing dates for the given days, and the value dates that belong to them.

        # C++ parity: overnightindexedcoupon.cpp:142-168.
        """
        index = self.overnight_index()
        if self._fixing_days == 0 and index.fixing_days() == 0:
            return value_dates[:-1], value_dates
        calendar = index.fixing_calendar()
        observed = [calendar.advance(d, -self._fixing_days, TimeUnit.Days) for d in value_dates]
        if self._fixing_days != index.fixing_days():
            # A deposit fixed that day starts on the index's own value date.
            # Forecasts read the curve there, or they would need a convexity
            # correction.
            value_dates = [index.value_date(d) for d in observed]
        return observed[:-1], value_dates

    # --- inspectors ----------------------------------------------------

    def value_dates(self) -> list[Date]:
        return list(self._value_dates)

    def fixing_dates(self) -> list[Date]:
        return list(self._fixing_dates)

    def interest_dates(self) -> list[Date]:
        return list(self._interest_dates)

    def dt(self) -> list[float]:
        return list(self._dt)

    def n(self) -> int:
        return self._n

    def index_fixings(self) -> list[float]:
        """The index's fixing on each fixing date.

        # C++ parity: ``indexFixings()`` (overnightindexedcoupon.cpp:226-231).
        """
        return [self._index.fixing(d) for d in self._fixing_dates]

    def averaging_method(self) -> RateAveraging:
        """# C++ parity: ``averagingMethod()`` (overnightindexedcoupon.hpp:118)."""
        return self._averaging_method

    def lockout_days(self) -> int:
        """# C++ parity: ``lockoutDays()`` (overnightindexedcoupon.hpp:120)."""
        return self._lockout_days

    def apply_observation_shift(self) -> bool:
        """# C++ parity: ``applyObservationShift()`` (overnightindexedcoupon.hpp)."""
        return self._apply_observation_shift

    def compound_spread_daily(self) -> bool:
        """# C++ parity: ``compoundSpreadDaily()`` (overnightindexedcoupon.hpp:126)."""
        return self._compound_spread_daily

    def rate_computation_start_date(self) -> Date:
        """# C++ parity: ``rateComputationStartDate()`` (hpp:133)."""
        return self._rate_computation_start_date

    def rate_computation_end_date(self) -> Date:
        """# C++ parity: ``rateComputationEndDate()`` (hpp:135)."""
        return self._rate_computation_end_date

    def can_apply_telescopic_formula(self) -> bool:
        """Whether a run of fixings is worth a ratio of two discount factors.

        # C++ parity: ``canApplyTelescopicFormula()`` (overnightindexedcoupon.hpp).
        """
        index_fixing_days = self.overnight_index().fixing_days()
        return self._fixing_days == index_fixing_days or (
            self._apply_observation_shift and index_fixing_days == 0
        )

    def fixing_date(self) -> Date:
        """The date the coupon is fully determined — the last fixing date.

        # C++ parity: ``fixingDate()`` (overnightindexedcoupon.hpp:141).
        """
        return self._fixing_dates[-1]

    def overnight_index(self) -> OvernightIndexProtocol:
        return self._index  # type: ignore[return-value]

    # --- rates and amounts ---------------------------------------------

    def amount(self) -> float:
        """The payment, on the rounded rate if a precision was given.

        # C++ parity: overnightindexedcoupon.cpp:205-213.
        """
        rate = self.rate()
        if self._rounding_precision is not None:
            rate = ClosestRounding(self._rounding_precision)(rate)
        return rate * self.accrual_period() * self.nominal()

    def accrued_amount(self, d: Date) -> float:
        """Interest accrued up to ``d`` on the fixings up to ``d``.

        # C++ parity: overnightindexedcoupon.cpp:193-203.
        """
        if d <= self._accrual_start_date or d > self._payment_date:
            return 0.0
        upto = d if self.trading_ex_coupon(d) else min(d, self._accrual_end_date)
        return self.nominal() * self.average_rate(upto) * self.accrued_period(d)

    def average_rate(self, d: Date) -> float:
        """The coupon rate over the fixings up to ``d``.

        # C++ parity: ``averageRate`` (overnightindexedcoupon.cpp:215-224).
        """
        pricer = self._pricer
        qassert.require(pricer is not None, "pricer not set")
        assert pricer is not None
        pricer.initialize(self)
        if isinstance(pricer, OvernightIndexedCouponPricer):
            return pricer.average_rate(d)
        return pricer.swaplet_rate()

    def effective_spread(self) -> float:
        """What the spread adds to the geared rate; the spread itself unless it compounds.

        # C++ parity: overnightindexedcoupon.cpp:242-253.
        """
        if not self._compound_spread_daily or self._averaging_method == RateAveraging.Simple:
            return self.spread()
        return self._compounding_pricer().effective_spread()

    def effective_index_fixing(self) -> float:
        """The compounded rate without gearing and spread.

        # C++ parity: overnightindexedcoupon.cpp:255-265.
        """
        qassert.require(
            self._averaging_method != RateAveraging.Simple,
            "Average OIS Coupon does not have an effectiveIndexFixing",
        )
        return self._compounding_pricer().effective_index_fixing()

    def _compounding_pricer(self) -> CompoundingOvernightIndexedCouponPricer:
        pricer = self._pricer
        qassert.require(
            isinstance(pricer, CompoundingOvernightIndexedCouponPricer),
            "OvernightIndexedCoupon::effectiveSpread(): expected OvernightIndexedCouponPricer",
        )
        assert isinstance(pricer, CompoundingOvernightIndexedCouponPricer)
        pricer.initialize(self)
        return pricer

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(OvernightIndexedCoupon, self, visitor):
            super().accept(visitor)


class OvernightLeg:
    """Chained builder for a sequence of overnight-indexed coupons.

    # C++ parity: ``OvernightLeg`` (overnightindexedcoupon.hpp:210-266,
    # .cpp:419-687).
    """

    def __init__(self, schedule: Schedule, overnight_index: OvernightIndexProtocol) -> None:
        # C++ parity: .cpp:419-422 — the payment calendar defaults to the
        # schedule's calendar.
        self._schedule: Schedule = schedule
        self._overnight_index: OvernightIndexProtocol = overnight_index
        self._notionals: list[float] = []
        self._payment_day_counter: DayCounter | None = None
        self._payment_calendar: Calendar = schedule.calendar
        self._payment_adjustment: BusinessDayConvention = BusinessDayConvention.Following
        self._payment_lag: int = 0
        self._gearings: list[float] = []
        self._spreads: list[float] = []
        self._telescopic_value_dates: bool = False
        self._averaging_method: RateAveraging = RateAveraging.Compound
        self._lookback_days: int | None = None
        self._lockout_days: int = 0
        self._apply_observation_shift: bool = False
        self._compound_spread_daily: bool = False
        self._rounding_precision: int | None = None
        self._caps: list[float | None] = []
        self._floors: list[float | None] = []
        self._naked_option: bool = False
        self._daily_cap_floor: bool = False
        self._in_arrears: bool = True
        self._last_recent_period: Period | None = None
        self._last_recent_period_calendar: Calendar | None = None
        self._payment_dates: list[Date] = []
        self._coupon_pricer: OvernightIndexedCouponPricer | None = None

    # --- chained setters -----------------------------------------------

    def with_notionals(self, notionals: float | Sequence[float]) -> OvernightLeg:
        """# C++ parity: ``withNotionals`` (.cpp:424-432)."""
        self._notionals = cfv.as_float_list(notionals)
        return self

    def with_payment_day_counter(self, day_counter: DayCounter) -> OvernightLeg:
        """# C++ parity: ``withPaymentDayCounter`` (.cpp:434-437)."""
        self._payment_day_counter = day_counter
        return self

    def with_payment_adjustment(self, convention: BusinessDayConvention) -> OvernightLeg:
        """# C++ parity: ``withPaymentAdjustment`` (.cpp:439-443)."""
        self._payment_adjustment = convention
        return self

    def with_payment_calendar(self, calendar: Calendar) -> OvernightLeg:
        """# C++ parity: ``withPaymentCalendar`` (.cpp:445-448)."""
        self._payment_calendar = calendar
        return self

    def with_payment_lag(self, lag: int) -> OvernightLeg:
        """# C++ parity: ``withPaymentLag`` (.cpp:450-453)."""
        self._payment_lag = lag
        return self

    def with_gearings(self, gearings: float | Sequence[float]) -> OvernightLeg:
        """# C++ parity: ``withGearings`` (.cpp:455-463)."""
        self._gearings = cfv.as_float_list(gearings)
        return self

    def with_spreads(self, spreads: float | Sequence[float]) -> OvernightLeg:
        """# C++ parity: ``withSpreads`` (.cpp:465-473)."""
        self._spreads = cfv.as_float_list(spreads)
        return self

    def with_telescopic_value_dates(self, telescopic_value_dates: bool) -> OvernightLeg:
        """# C++ parity: ``withTelescopicValueDates`` (.cpp:475-478)."""
        self._telescopic_value_dates = telescopic_value_dates
        return self

    def with_averaging_method(self, averaging_method: RateAveraging) -> OvernightLeg:
        """# C++ parity: ``withAveragingMethod`` (.cpp:480-483).

        Selects the coupon's default pricer: compounded or arithmetically
        averaged daily fixings.
        """
        self._averaging_method = averaging_method
        return self

    def with_lookback_days(self, lookback_days: int | None) -> OvernightLeg:
        """``None``, the default, stands for the index's own fixing days.

        # C++ parity: ``withLookbackDays`` (.cpp:485-488).
        """
        self._lookback_days = lookback_days
        return self

    def with_lockout_days(self, lockout_days: int) -> OvernightLeg:
        """# C++ parity: ``withLockoutDays`` (.cpp:489-492)."""
        self._lockout_days = lockout_days
        return self

    def with_observation_shift(self, apply_observation_shift: bool = True) -> OvernightLeg:
        """# C++ parity: ``withObservationShift`` (.cpp:497-500)."""
        self._apply_observation_shift = apply_observation_shift
        return self

    def compounding_spread_daily(self, compound_spread_daily: bool = True) -> OvernightLeg:
        """# C++ parity: ``compoundingSpreadDaily`` (.cpp:502-505)."""
        self._compound_spread_daily = compound_spread_daily
        return self

    def with_rounding_precision(self, rounding_precision: int) -> OvernightLeg:
        """# C++ parity: ``withRoundingPrecision`` (.cpp:493-496)."""
        self._rounding_precision = rounding_precision
        return self

    def with_caps(self, caps: float | Sequence[float | None]) -> OvernightLeg:
        """# C++ parity: ``withCaps`` (.cpp:507-515)."""
        self._caps = cfv.as_optional_list(caps)
        return self

    def with_floors(self, floors: float | Sequence[float | None]) -> OvernightLeg:
        """# C++ parity: ``withFloors`` (.cpp:517-525)."""
        self._floors = cfv.as_optional_list(floors)
        return self

    def with_naked_option(self, naked_option: bool = True) -> OvernightLeg:
        """# C++ parity: ``withNakedOption`` (.cpp:527-530)."""
        self._naked_option = naked_option
        return self

    def with_daily_cap_floor(self, daily_cap_floor: bool = True) -> OvernightLeg:
        """# C++ parity: ``withDailyCapFloor`` (.cpp:532-535)."""
        self._daily_cap_floor = daily_cap_floor
        return self

    def in_arrears(self, in_arrears: bool = True) -> OvernightLeg:
        """# C++ parity: ``inArrears`` (.cpp:537-540).

        Default **True** (as in C++): the rate is observed over the coupon's
        own accrual period. Setting it False moves the observation window
        back to the previous period (an *in-advance* fixing).
        """
        self._in_arrears = in_arrears
        return self

    def with_last_recent_period(self, last_recent_period: Period | None) -> OvernightLeg:
        """# C++ parity: ``withLastRecentPeriod`` (.cpp:542-545).

        Shortens the observation window to the last ``period`` before the
        rate-computation end date.
        """
        self._last_recent_period = last_recent_period
        return self

    def with_last_recent_period_calendar(self, calendar: Calendar) -> OvernightLeg:
        """# C++ parity: ``withLastRecentPeriodCalendar`` (.cpp:547-550)."""
        self._last_recent_period_calendar = calendar
        return self

    def with_payment_dates(self, payment_dates: Sequence[Date]) -> OvernightLeg:
        """# C++ parity: ``withPaymentDates`` (.cpp:553-556).

        Overrides the computed payment dates entirely; must supply exactly
        one date per calculation period.
        """
        self._payment_dates = list(payment_dates)
        return self

    def with_coupon_pricer(self, coupon_pricer: OvernightIndexedCouponPricer) -> OvernightLeg:
        """# C++ parity: ``withCouponPricer`` (.cpp:558-561).

        The pricer must match the averaging method, as in C++.
        """
        self._coupon_pricer = coupon_pricer
        return self

    # --- operator Leg() -------------------------------------------------

    def _rate_computation_dates(
        self, i: int, start: Date, end: Date, calendar: Calendar
    ) -> tuple[Date, Date]:
        """# C++ parity: .cpp:625-651 — in-arrears vs in-advance observation."""
        schedule = self._schedule
        if self._in_arrears:
            rate_start, rate_end = start, end
        elif i > 0:
            rate_start, rate_end = schedule.date(i - 1), schedule.date(i)
        else:
            rate_end = start
            if schedule.has_tenor() and schedule.tenor.length != 0:
                rate_start = calendar.adjust(
                    start - schedule.tenor, BusinessDayConvention.Preceding
                )
            else:
                rate_start = calendar.adjust(
                    start - (end - start), BusinessDayConvention.Preceding
                )
        if self._last_recent_period is not None:
            cal = (
                self._last_recent_period_calendar
                if self._last_recent_period_calendar is not None
                else calendar
            )
            rate_start = cal.advance_period(rate_end, -self._last_recent_period)
        return rate_start, rate_end

    def build(self) -> list[CashFlow]:
        """Build the leg.

        # C++ parity: ``OvernightLeg::operator Leg()`` (.cpp:563-687).
        """
        qassert.require(len(self._notionals) > 0, "no notional given")
        if self._coupon_pricer is not None:
            if self._averaging_method == RateAveraging.Compound:
                qassert.require(
                    isinstance(self._coupon_pricer, CompoundingOvernightIndexedCouponPricer),
                    "Wrong coupon pricer provided, provide a "
                    "CompoundingOvernightIndexedCouponPricer",
                )
            else:
                qassert.require(
                    isinstance(
                        self._coupon_pricer, ArithmeticAveragedOvernightIndexedCouponPricer
                    ),
                    "Wrong coupon pricer provided, provide a "
                    "ArithmeticAveragedOvernightIndexedCouponPricer",
                )

        schedule = self._schedule
        calendar = schedule.calendar
        payment_calendar = self._payment_calendar
        if calendar.empty():
            calendar = payment_calendar
        if calendar.empty():
            calendar = WeekendsOnly()
        if payment_calendar.empty():
            payment_calendar = calendar
        n = len(schedule) - 1
        if self._payment_dates:
            qassert.require(
                len(self._payment_dates) == n,
                f"Expected the number of explicit payment dates "
                f"({len(self._payment_dates)}) to equal the number of "
                f"calculation periods ({n})",
            )

        day_counter = (
            self._payment_day_counter
            if self._payment_day_counter is not None
            else self._overnight_index.day_counter()
        )
        cashflows: list[CashFlow] = []
        for i in range(n):
            start = schedule.date(i)
            end = schedule.date(i + 1)
            payment_date = (
                self._payment_dates[i]
                if self._payment_dates
                else payment_calendar.advance(
                    end, self._payment_lag, TimeUnit.Days, self._payment_adjustment
                )
            )
            # C++ parity: .cpp:615-621 — the stub reference periods use the
            # *payment* adjustment here, not the schedule's own convention.
            ref_start, ref_end = start, end
            if schedule.has_is_regular():
                if i == 0 and not schedule.is_regular_at(1):
                    ref_start = calendar.adjust(
                        end - schedule.tenor, self._payment_adjustment
                    )
                if i == n - 1 and not schedule.is_regular_at(n):
                    ref_end = calendar.adjust(
                        start + schedule.tenor, self._payment_adjustment
                    )
            rate_start, rate_end = self._rate_computation_dates(i, start, end, calendar)

            gearing = cfv.get(self._gearings, i, 1.0)
            nominal = cfv.get(self._notionals, i, 1.0)
            if close_enough(gearing, 0.0):
                cashflows.append(
                    FixedRateCoupon.from_rate(
                        payment_date,
                        nominal,
                        cfv.effective_fixed_rate(self._spreads, self._caps, self._floors, i),
                        day_counter,
                        start,
                        end,
                        ref_start,
                        ref_end,
                    )
                )
                continue

            coupon = OvernightIndexedCoupon(
                payment_date,
                nominal,
                start,
                end,
                self._overnight_index,
                gearing,
                cfv.get(self._spreads, i, 0.0),
                ref_start,
                ref_end,
                day_counter,
                self._telescopic_value_dates,
                self._averaging_method,
                self._lookback_days,
                self._lockout_days,
                self._apply_observation_shift,
                self._compound_spread_daily,
                rate_start,
                rate_end,
                rounding_precision=self._rounding_precision,
            )
            if self._coupon_pricer is not None:
                coupon.set_pricer(self._coupon_pricer)
            cap = cfv.get_or_none(self._caps, i)
            floor = cfv.get_or_none(self._floors, i)
            if cap is None and floor is None:
                cashflows.append(coupon)
            else:
                capped = CappedFlooredOvernightIndexedCoupon(
                    coupon, cap, floor, self._naked_option, self._daily_cap_floor
                )
                if self._coupon_pricer is not None:
                    capped.set_pricer(self._coupon_pricer)
                cashflows.append(capped)
        return cashflows


# CompoundingOvernightIndexedCouponPricer is re-exported for backwards-compatible
# imports; it lives in ``overnight_indexed_coupon_pricer``.
__all__ = [
    "CompoundingOvernightIndexedCouponPricer",
    "OvernightIndexedCoupon",
    "OvernightLeg",
]
