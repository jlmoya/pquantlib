"""Overnight-indexed coupon pricers — compounding + arithmetic average.

# C++ parity: ql/cashflows/overnightindexedcouponpricer.{hpp,cpp} (v1.43).

- :class:`OvernightIndexedCouponPricer` — abstract base: the coupon being
  priced and the optionlet volatility the Black pricers use.
- :class:`CompoundingOvernightIndexedCouponPricer` — daily **compounded** rate::

      rate = (prod_i (1 + fixing_i * dt_i) - 1) / tau

- :class:`ArithmeticAveragedOvernightIndexedCouponPricer` — arithmetically
  **averaged** rate (Katsumi Takada 2011)::

      rate = sum_i fixing_i * dt_i / accrued_period

Fixings before the evaluation date are read from the index's history and must
be there; today's is used if it has been published; the rest is forecast. A run
of forecast fixings is worth a ratio of two discount factors on the index's
curve, and C++ evaluates that ratio where the coupon allows it, so the port does
too: the product of the single fixings differs in the last digits.

Python divergences from C++:

- An index that only satisfies ``OvernightIndexProtocol`` may have no history
  and no curve to look at. Its ``fixing`` is then asked for every date.
- C++ *privatises* the one-argument ``capletRate(Rate)`` /
  ``floorletRate(Rate)`` it inherits from ``FloatingRateCouponPricer``
  (overnightindexedcouponpricer.hpp:52-53) so that only the two-argument
  ``(strike, dailyCapFloor)`` forms are reachable through a base-class
  handle. Python has no such access control; the one-argument forms stay
  visible and simply delegate to the two-argument ones with
  ``daily_cap_floor=False``, which is what the C++ Black pricers do too.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from bisect import bisect_left
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.coupon_pricer import CouponPricer
from pquantlib.exceptions import LibraryException
from pquantlib.math import ieee
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import observe, stop_observing
from pquantlib.termstructures.extrapolator import Extrapolator
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.date import Date

if TYPE_CHECKING:
    from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
    from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
    from pquantlib.termstructures.protocols import OvernightIndexProtocol, YieldTermStructureProtocol
    from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
        OptionletVolatilityStructure,
    )
    from pquantlib.time.time_series import TimeSeries


def _divide(x: float, y: float) -> float:
    """``x / y`` as C++ evaluates it: infinite or NaN over zero, not an exception."""
    if y != 0.0:
        return x / y
    if x == 0.0 or math.isnan(x):
        return math.nan
    return math.copysign(math.inf, x) * math.copysign(1.0, y)


def _forwarding_curve(index: OvernightIndexProtocol) -> YieldTermStructureProtocol | None:
    """The curve the index forecasts on; ``None`` if this kind of index has no such thing."""
    accessor = getattr(index, "forecast_term_structure", None)
    if accessor is None:
        return None
    curve: YieldTermStructureProtocol | None = accessor()
    qassert.require(linked(curve) is not None, f"null term structure set to this instance of {index.name()}")
    return curve


class OvernightIndexedCouponPricer(CouponPricer):
    """Abstract base pricer for overnight-indexed floating coupons.

    # C++ parity: ``OvernightIndexedCouponPricer`` in
    # overnightindexedcouponpricer.hpp:51-101 + .cpp:38-68.
    """

    def __init__(
        self,
        caplet_volatility: OptionletVolatilityStructure | None = None,
        effective_volatility_input: bool = False,
    ) -> None:
        super().__init__()
        self._coupon: OvernightIndexedCoupon | None = None
        self._caplet_vol: OptionletVolatilityStructure | None = caplet_volatility
        self._effective_volatility_input: bool = effective_volatility_input
        # ``Null<Real>`` until a caplet / floorlet has actually been priced.
        self._effective_caplet_volatility: float | None = None
        self._effective_floorlet_volatility: float | None = None
        observe(self, caplet_volatility)

    def initialize(self, coupon: FloatingRateCoupon) -> None:
        """Bind the (overnight) coupon being priced.

        # C++ parity: overnightindexedcouponpricer.cpp:46-56 — a
        # ``CappedFlooredOvernightIndexedCoupon`` is unwrapped to its
        # underlying coupon, anything else that is not an
        # ``OvernightIndexedCoupon`` is rejected.
        """
        from pquantlib.cashflows.capped_floored_coupon import (  # noqa: PLC0415
            CappedFlooredOvernightIndexedCoupon,
        )
        from pquantlib.cashflows.overnight_indexed_coupon import (  # noqa: PLC0415
            OvernightIndexedCoupon,
        )

        if isinstance(coupon, CappedFlooredOvernightIndexedCoupon):
            self._coupon = coupon.underlying()
            return
        qassert.require(
            isinstance(coupon, OvernightIndexedCoupon),
            "OvernightIndexedCouponPricer: unsupported coupon type",
        )
        assert isinstance(coupon, OvernightIndexedCoupon)
        self._coupon = coupon

    # --- optionlet volatility wiring -----------------------------------

    def caplet_volatility(self) -> OptionletVolatilityStructure | None:
        """# C++ parity: ``capletVolatility()`` (hpp:73-75)."""
        return self._caplet_vol

    def set_caplet_volatility(self, caplet_volatility: OptionletVolatilityStructure | None = None) -> None:
        """Re-link the optionlet vol surface and notify observers.

        # C++ parity: ``setCapletVolatility`` (hpp:64-71).
        """
        stop_observing(self, self._caplet_vol)
        self._caplet_vol = caplet_volatility
        observe(self, caplet_volatility)
        self.update()

    def effective_volatility_input(self) -> bool:
        """# C++ parity: ``effectiveVolatilityInput()`` (cpp:58-60)."""
        return self._effective_volatility_input

    def set_effective_volatility_input(self, effective_volatility_input: bool) -> None:
        """# C++ parity: ``setEffectiveVolatilityInput`` (hpp:77-79)."""
        self._effective_volatility_input = effective_volatility_input

    def effective_caplet_volatility(self) -> float | None:
        """Effective vol recorded by the last ``caplet_rate`` call, else ``None``.

        # C++ parity: ``effectiveCapletVolatility()`` (cpp:62-64) — C++
        # returns ``Null<Real>`` before the first call; Python returns
        # ``None``.
        """
        return self._effective_caplet_volatility

    def effective_floorlet_volatility(self) -> float | None:
        """# C++ parity: ``effectiveFloorletVolatility()`` (cpp:66-68)."""
        return self._effective_floorlet_volatility

    # --- pure virtuals (C++ hpp:92-94) ---------------------------------

    @abstractmethod
    def caplet_rate(self, effective_cap: float, daily_cap_floor: bool = False) -> float:
        """Caplet rate; ``daily_cap_floor`` selects the per-day cap formula.

        # C++ parity: ``virtual Rate capletRate(Rate, bool) const = 0``
        # (hpp:92). C++ additionally *privatises* the inherited one-argument
        # form; Python keeps it visible with ``daily_cap_floor=False``.
        """

    @abstractmethod
    def floorlet_rate(self, effective_floor: float, daily_cap_floor: bool = False) -> float:
        """# C++ parity: ``virtual Rate floorletRate(Rate, bool) const = 0`` (hpp:93)."""

    @abstractmethod
    def average_rate(self, date: Date) -> float:
        """Coupon rate accrued up to ``date``.

        # C++ parity: ``virtual Rate averageRate(const Date&) const = 0`` (hpp:94).
        """

    # --- shared helpers ------------------------------------------------

    def _coupon_required(self) -> OvernightIndexedCoupon:
        qassert.require(self._coupon is not None, "coupon not set")
        assert self._coupon is not None
        return self._coupon

    def _number_of_fixings(self, date: Date) -> int:
        """How many fixings have started to earn interest before ``date``.

        # C++ parity: anonymous ``determineNumberOfFixings`` (cpp:32-37).
        """
        interest_dates = self._coupon_required().interest_dates()
        return bisect_left(interest_dates, date, 0, len(interest_dates) - 1)

    def _stored_fixings(self, n: int) -> list[float]:
        """The first of ``n`` fixings, as far as they are already known.

        # C++ parity: cpp:131-162 and :285-322 — a fixing before today must be
        # in the index's history, today's may be missing. Lockout can repeat
        # today's date; as in C++ only the first of them is taken here, and the
        # others count as forecast.
        """
        coupon = self._coupon_required()
        index = coupon.overnight_index()
        time_series = getattr(index, "time_series", None)
        if time_series is None:
            return []
        # Not past_fixing: C++ looks into the history even if the index has another source of past fixings.
        history: TimeSeries[float] = time_series()
        today = ObservableSettings().evaluation_date_or_today()
        fixings: list[float] = []
        for d in coupon.fixing_dates()[:n]:
            if d > today:
                break
            fixing = history[d]
            if fixing is not None:
                fixings.append(fixing)
            elif d < today:
                qassert.fail(f"Missing {index.name()} fixing for {d}")
            if d == today:
                break
        return fixings

    def _forecast_fixing(self, i: int) -> float:
        coupon = self._coupon_required()
        d = coupon.fixing_dates()[i]
        # A later fixing is forecast even if one has been stored for it.
        return coupon.overnight_index().fixing(d, d > ObservableSettings().evaluation_date_or_today())


class CompoundingOvernightIndexedCouponPricer(OvernightIndexedCouponPricer):
    """Daily-compounded overnight rate pricer.

    # C++ parity: ``CompoundingOvernightIndexedCouponPricer`` in
    # overnightindexedcouponpricer.{hpp,cpp}.
    """

    def __init__(
        self,
        caplet_volatility: OptionletVolatilityStructure | None = None,
        effective_volatility_input: bool = False,
    ) -> None:
        super().__init__(caplet_volatility, effective_volatility_input)
        self._swaplet_rate: float = 0.0
        self._effective_spread: float = 0.0
        self._effective_index_fixing: float = 0.0

    def _compute(self, date: Date) -> tuple[float, float, float]:
        """``(swaplet rate, effective spread, effective index fixing)`` up to ``date``.

        # C++ parity: overnightindexedcouponpricer.cpp:109-259.
        """
        coupon = self._coupon_required()
        index = coupon.overnight_index()
        value_dates = coupon.value_dates()
        interest_dates = coupon.interest_dates()
        dt = coupon.dt()
        day_counter = index.day_counter()
        daily_spread = coupon.spread() if coupon.compound_spread_daily() else 0.0
        shifted = coupon.apply_observation_shift() and coupon.fixing_days() > 0

        n = self._number_of_fixings(date)
        # The second factor leaves out a spread that compounds.
        factor = 1.0
        factor_without_spread = 1.0

        def compound(i: int, fixing: float) -> None:
            nonlocal factor, factor_without_spread
            whole = shifted or date >= interest_dates[i + 1]
            span = dt[i] if whole else day_counter.year_fraction(interest_dates[i], date)
            growth = 1.0 + fixing * span
            factor_without_spread *= growth
            factor *= growth + daily_spread * span

        stored = self._stored_fixings(n)
        for i, fixing in enumerate(stored):
            compound(i, fixing)
        i = len(stored)

        curve = _forwarding_curve(index) if i < n else None
        if curve is not None:
            self._check_curve_range(curve, value_dates[i], value_dates[n])
            if coupon.can_apply_telescopic_formula():
                # A period that starts on a fixing holiday earns only part of
                # its first fixing, which the discount ratio would count whole.
                holiday_start = i == 0 and not shifted and value_dates[0] < interest_dates[0]
                start = 1 if holiday_start else i
                # The same goes for the fixing that is running at ``date``, and
                # the ones after the lockout date are not the curve's.
                end = min(n, len(value_dates) - 1 - coupon.lockout_days())
                if not shifted and value_dates[end] > date:
                    end -= 1
                if start < end:
                    for k in range(i, start):
                        compound(k, self._forecast_fixing(k))
                    ratio = curve.discount(value_dates[start]) / curve.discount(value_dates[end])
                    factor *= ratio
                    factor_without_spread *= ratio
                    i = end
        for k in range(i, n):
            compound(k, self._forecast_fixing(k))

        if shifted:
            tau = day_counter.year_fraction(value_dates[0], value_dates[n])
        else:
            tau = day_counter.year_fraction(interest_dates[0], min(date, interest_dates[n]))
        rate = _divide(factor - 1.0, tau)
        if not coupon.compound_spread_daily():
            return coupon.gearing() * rate + coupon.spread(), coupon.spread(), rate
        effective_spread = rate - _divide(factor_without_spread - 1.0, tau)
        return coupon.gearing() * rate, effective_spread, rate - effective_spread

    def _check_curve_range(self, curve: YieldTermStructureProtocol, start: Date, end: Date) -> None:
        """# C++ parity: overnightindexedcouponpricer.cpp:171-177."""
        extrapolates = isinstance(curve, Extrapolator) and curve.allows_extrapolation()
        if curve.reference_date() <= start and (extrapolates or end <= curve.max_date()):
            return
        curve_end = Date.max_date() if extrapolates else curve.max_date()
        qassert.fail(
            f"coupon requires a range [{start}, {end}] wider than is supported by the term "
            f"structure for instance of{self._coupon_required().overnight_index().name()} "
            f"[{curve.reference_date()}, {curve_end}]"
        )

    def swaplet_rate(self) -> float:
        coupon = self._coupon_required()
        sr, es, ef = self._compute(coupon.accrual_end_date())
        self._swaplet_rate = sr
        self._effective_spread = es
        self._effective_index_fixing = ef
        return sr

    def average_rate(self, date: Date) -> float:
        """Compounded rate up to ``date``. C++ parity: cpp:91-94."""
        return self._compute(date)[0]

    def effective_spread(self) -> float:
        """C++ parity: cpp:96-100."""
        self._effective_spread = self._compute(self._coupon_required().accrual_end_date())[1]
        return self._effective_spread

    def effective_index_fixing(self) -> float:
        """C++ parity: cpp:102-106."""
        self._effective_index_fixing = self._compute(self._coupon_required().accrual_end_date())[2]
        return self._effective_index_fixing

    # cap/floor not available on the compounding pricer (C++ QL_FAIL).
    def swaplet_price(self) -> float:
        msg = "swapletPrice not available"
        raise LibraryException(msg)

    def caplet_price(self, effective_cap: float) -> float:
        del effective_cap
        msg = "capletPrice not available"
        raise LibraryException(msg)

    def caplet_rate(self, effective_cap: float, daily_cap_floor: bool = False) -> float:
        """# C++ parity: hpp:118 (one-arg) + hpp:122-124 (two-arg) — both QL_FAIL."""
        del effective_cap
        if daily_cap_floor:
            msg = "CompoundingOvernightIndexedCouponPricer::capletRate(Rate, bool) not implemented"
            raise LibraryException(msg)
        msg = "capletRate not available"
        raise LibraryException(msg)

    def floorlet_price(self, effective_floor: float) -> float:
        del effective_floor
        msg = "floorletPrice not available"
        raise LibraryException(msg)

    def floorlet_rate(self, effective_floor: float, daily_cap_floor: bool = False) -> float:
        """# C++ parity: hpp:120 (one-arg) + hpp:125-127 (two-arg) — both QL_FAIL."""
        del effective_floor
        if daily_cap_floor:
            msg = "CompoundingOvernightIndexedCouponPricer::floorletRate(Rate, bool) not implemented"
            raise LibraryException(msg)
        msg = "floorletRate not available"
        raise LibraryException(msg)


class ArithmeticAveragedOvernightIndexedCouponPricer(OvernightIndexedCouponPricer):
    """Arithmetically-averaged overnight rate pricer.

    # C++ parity: ``ArithmeticAveragedOvernightIndexedCouponPricer`` in
    # overnightindexedcouponpricer.{hpp,cpp}. Reference: Katsumi Takada 2011,
    # "Valuation of Arithmetically Average of Fed Funds Rates and Construction
    # of the US Dollar Swap Yield Curve".

    A fixing of the average is paid later than a deposit of that day would be.
    With a non-zero ``volatility`` each forecast fixing is adjusted for that
    delay in a Hull-White model with the given ``mean_reversion``. ``by_approx``
    replaces the sum of the forecast fixings by Takada's approximation, the
    logarithm of one discount ratio.
    """

    def __init__(
        self,
        mean_reversion: float = 0.03,
        volatility: float = 0.0,
        by_approx: bool = False,
        caplet_volatility: OptionletVolatilityStructure | None = None,
        effective_volatility_input: bool = False,
    ) -> None:
        super().__init__(caplet_volatility, effective_volatility_input)
        self._mrs: float = mean_reversion
        self._vol: float = volatility
        self._by_approx: bool = by_approx

    def average_rate(self, date: Date) -> float:
        """Arithmetic-average rate up to ``date``.

        # C++ parity: overnightindexedcouponpricer.cpp:265-367.
        """
        coupon = self._coupon_required()
        index = coupon.overnight_index()
        value_dates = coupon.value_dates()
        interest_dates = coupon.interest_dates()
        dt = coupon.dt()
        day_counter = index.day_counter()
        n = self._number_of_fixings(date)

        accumulated = 0.0
        stored = self._stored_fixings(n)
        for i, fixing in enumerate(stored):
            whole = date >= interest_dates[i + 1]
            accumulated += fixing * (dt[i] if whole else day_counter.year_fraction(interest_dates[i], date))
        first = len(stored)

        curve = _forwarding_curve(index) if first < n else None
        if curve is None:
            for i in range(first, n):
                accumulated += self._forecast_fixing(i) * dt[i]
        else:
            curve_day_counter = curve.day_counter()
            times = [
                curve_day_counter.year_fraction(curve.reference_date(), d) for d in value_dates[: n + 1]
            ]
            if self._by_approx:
                ratio = curve.discount(value_dates[first]) / curve.discount(value_dates[n])
                accumulated += (
                    ieee.log(ratio)
                    - self._conv_adj1(times[first], times[n])
                    - self._conv_adj2(times[first], times[n])
                )
            else:
                # Forecast fixings count for their whole period, also the one
                # that is running at ``date``.
                for i in range(first, n):
                    adjustment = self._payment_delay_adjustment(times[i], times[i + 1], times[n])
                    accumulated += adjustment * (1.0 + self._forecast_fixing(i) * dt[i]) - 1.0

        rate = _divide(accumulated, coupon.accrued_period(date))
        return coupon.gearing() * rate + coupon.spread()

    def _payment_delay_adjustment(self, start: float, end: float, payment: float) -> float:
        """# C++ parity: ``convAdj`` (overnightindexedcouponpricer.cpp:356-360)."""
        mrs = self._mrs
        return ieee.exp(
            0.5
            * (self._vol * self._vol)
            / ieee.power(mrs, 3.0)
            * (ieee.exp(2 * mrs * start) - 1)
            * (ieee.exp(-mrs * end) - ieee.exp(-mrs * payment))
            * (ieee.exp(-mrs * end) - ieee.exp(-mrs * start))
        )

    def _conv_adj1(self, ts: float, te: float) -> float:
        """# C++ parity: ``convAdj1`` (overnightindexedcouponpricer.cpp:369-372)."""
        mrs = self._mrs
        return (
            self._vol
            * self._vol
            / (4.0 * ieee.power(mrs, 3.0))
            * (1.0 - ieee.exp(-2.0 * mrs * ts))
            * ieee.power(1.0 - ieee.exp(-mrs * (te - ts)), 2.0)
        )

    def _conv_adj2(self, ts: float, te: float) -> float:
        """# C++ parity: ``convAdj2`` (overnightindexedcouponpricer.cpp:374-378)."""
        mrs = self._mrs
        return (
            self._vol
            * self._vol
            / (2.0 * (mrs * mrs))
            * (
                (te - ts)
                - ieee.power(1.0 - ieee.exp(-mrs * (te - ts)), 2.0) / mrs
                - (1.0 - ieee.exp(-2.0 * mrs * (te - ts))) / (2.0 * mrs)
            )
        )

    def swaplet_rate(self) -> float:
        return self.average_rate(self._coupon_required().accrual_end_date())

    def swaplet_price(self) -> float:
        msg = "swapletPrice not available"
        raise LibraryException(msg)

    def caplet_price(self, effective_cap: float) -> float:
        del effective_cap
        msg = "capletPrice not available"
        raise LibraryException(msg)

    def caplet_rate(self, effective_cap: float, daily_cap_floor: bool = False) -> float:
        """# C++ parity: hpp:157 (one-arg) + hpp:160-162 (two-arg) — both QL_FAIL."""
        del effective_cap
        if daily_cap_floor:
            msg = "ArithmeticAveragedOvernightIndexedCouponPricer::capletRate(Rate, bool) not implemented"
            raise LibraryException(msg)
        msg = "capletRate not available"
        raise LibraryException(msg)

    def floorlet_price(self, effective_floor: float) -> float:
        del effective_floor
        msg = "floorletPrice not available"
        raise LibraryException(msg)

    def floorlet_rate(self, effective_floor: float, daily_cap_floor: bool = False) -> float:
        """# C++ parity: hpp:159 (one-arg) + hpp:163-165 (two-arg) — both QL_FAIL."""
        del effective_floor
        if daily_cap_floor:
            msg = "ArithmeticAveragedOvernightIndexedCouponPricer::floorletRate(Rate, bool) not implemented"
            raise LibraryException(msg)
        msg = "floorletRate not available"
        raise LibraryException(msg)
