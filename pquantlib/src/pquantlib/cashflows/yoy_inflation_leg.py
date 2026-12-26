"""YoYInflationLeg — chained builder for a leg of year-on-year inflation coupons.

# C++ parity: ``class yoyInflationLeg`` (ql/cashflows/yoyinflationcoupon.{hpp,cpp}).

It is in a module of its own because the capped and floored coupons import the
module of the plain ones.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows import cash_flow_vectors as cfv
from pquantlib.cashflows.capflored_inflation_coupon import CappedFlooredYoYInflationCoupon
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
from pquantlib.cashflows.yoy_inflation_coupon_pricer import YoYInflationCouponPricer
from pquantlib.time.business_day_convention import BusinessDayConvention

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.inflation.cpi import InterpolationType
    from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.period import Period
    from pquantlib.time.schedule import Schedule


class YoYInflationLeg:
    """Builds plain, capped and floored year-on-year inflation coupons.

    Each setter takes one value for all periods or one per period, the last of
    which goes on for the periods after it. ``None`` among caps or floors is
    C++'s ``Null<Rate>()``: that period has none. A period without gearing pays
    its spread as a fixed rate, within the cap and the floor.

    The coupons get a pricer only when the leg has no caps and no floors.
    """

    def __init__(
        self,
        schedule: Schedule,
        payment_calendar: Calendar,
        index: YoYInflationIndex,
        observation_lag: Period,
        interpolation: InterpolationType,
    ) -> None:
        self._schedule: Schedule = schedule
        self._payment_calendar: Calendar = payment_calendar
        self._index: YoYInflationIndex = index
        self._observation_lag: Period = observation_lag
        self._interpolation: InterpolationType = interpolation
        self._notionals: list[float] = []
        self._payment_day_counter: DayCounter | None = None
        self._payment_adjustment: BusinessDayConvention = BusinessDayConvention.ModifiedFollowing
        self._fixing_days: list[int] = []
        self._gearings: list[float] = []
        self._spreads: list[float] = []
        self._caps: list[float | None] = []
        self._floors: list[float | None] = []

    def with_notionals(self, notionals: float | Sequence[float]) -> YoYInflationLeg:
        self._notionals = cfv.as_float_list(notionals)
        return self

    def with_payment_day_counter(self, day_counter: DayCounter) -> YoYInflationLeg:
        self._payment_day_counter = day_counter
        return self

    def with_payment_adjustment(self, convention: BusinessDayConvention) -> YoYInflationLeg:
        self._payment_adjustment = convention
        return self

    def with_fixing_days(self, fixing_days: int | Sequence[int]) -> YoYInflationLeg:
        self._fixing_days = cfv.as_int_list(fixing_days)
        return self

    def with_gearings(self, gearings: float | Sequence[float]) -> YoYInflationLeg:
        self._gearings = cfv.as_float_list(gearings)
        return self

    def with_spreads(self, spreads: float | Sequence[float]) -> YoYInflationLeg:
        self._spreads = cfv.as_float_list(spreads)
        return self

    def with_caps(self, caps: float | Sequence[float | None]) -> YoYInflationLeg:
        self._caps = cfv.as_optional_list(caps)
        return self

    def with_floors(self, floors: float | Sequence[float | None]) -> YoYInflationLeg:
        self._floors = cfv.as_optional_list(floors)
        return self

    def build(self) -> list[CashFlow]:
        """# C++ parity: ``operator Leg()`` (yoyinflationcoupon.cpp:140-230)."""
        n = len(self._schedule) - 1
        day_counter = self._payment_day_counter
        qassert.require(day_counter is not None, "no payment daycounter given")
        assert day_counter is not None
        qassert.require(len(self._notionals) > 0, "no notional given")
        for name, values in (
            ("nominals", self._notionals),
            ("gearings", self._gearings),
            ("spreads", self._spreads),
            ("caps", self._caps),
            ("floors", self._floors),
        ):
            qassert.require(len(values) <= n, f"too many {name} ({len(values)}), only {n} required")

        schedule = self._schedule
        leg: list[CashFlow] = []
        for i in range(n):
            ref_start = start = schedule.date(i)
            ref_end = end = schedule.date(i + 1)
            payment_date = self._payment_calendar.adjust(end, self._payment_adjustment)
            if schedule.has_is_regular() and not schedule.is_regular_at(i + 1):
                convention = schedule.business_day_convention
                if i == 0:
                    ref_start = schedule.calendar.adjust(end - schedule.tenor, convention)
                if i == n - 1:
                    ref_end = schedule.calendar.adjust(start + schedule.tenor, convention)
            nominal = cfv.get(self._notionals, i, 1.0)
            gearing = cfv.get(self._gearings, i, 1.0)
            if gearing == 0.0:
                rate = cfv.effective_fixed_rate(self._spreads, self._caps, self._floors, i)
                leg.append(
                    FixedRateCoupon.from_rate(
                        payment_date, nominal, rate, day_counter, start, end, ref_start, ref_end
                    )
                )
                continue
            fixing_days = cfv.get(self._fixing_days, i, 0)
            spread = cfv.get(self._spreads, i, 0.0)
            if cfv.no_option(self._caps, self._floors, i):
                leg.append(
                    YoYInflationCoupon(
                        payment_date, nominal, start, end, fixing_days, self._index, self._observation_lag,
                        self._interpolation, day_counter, gearing, spread, ref_start, ref_end,
                    )
                )
            else:
                leg.append(
                    CappedFlooredYoYInflationCoupon(
                        payment_date, nominal, start, end, fixing_days, self._index, self._observation_lag,
                        self._interpolation, day_counter, gearing, spread, cfv.get_or_none(self._caps, i),
                        cfv.get_or_none(self._floors, i), ref_start, ref_end,
                    )
                )

        # Caps and floors need a pricer with a volatility, which the caller has to set.
        if not self._caps and not self._floors:
            pricer = YoYInflationCouponPricer()
            for coupon in leg:
                if isinstance(coupon, YoYInflationCoupon):
                    coupon.set_pricer(pricer)
        return leg


__all__ = ["YoYInflationLeg"]
