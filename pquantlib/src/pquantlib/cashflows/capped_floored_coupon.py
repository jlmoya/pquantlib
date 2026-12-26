"""CappedFlooredCoupon family — floating coupons wrapped with a cap/floor.

# C++ parity: ql/cashflows/capflooredcoupon.{hpp,cpp} (v1.42.1, 099987f0) +
# ql/cashflows/overnightindexedcoupon.{hpp,cpp} (the overnight variant).

A :class:`CappedFlooredCoupon` wraps a
:class:`~pquantlib.cashflows.floating_rate_coupon.FloatingRateCoupon` and
caps and/or floors its rate. The payoff of a capped coupon is
``N * T * min(aL + b, C)``; floored is ``N * T * max(aL + b, F)``; collared
combines both. Internally::

    rate = swapletRate + floorletRate - capletRate

with the caplet/floorlet rates supplied by the underlying coupon's pricer
(a vol-aware :class:`~pquantlib.cashflows.coupon_pricer.BlackIborCouponPricer`
for the Ibor case — W12-B upgraded that pricer to price optionlets).

Concrete variants build their own underlying:

* :class:`CappedFlooredIborCoupon` — IborCoupon underlying.
* :class:`CappedFlooredCmsCoupon` — CmsCoupon underlying (W12-A).

:class:`CappedFlooredOvernightIndexedCoupon` wraps an existing
OvernightIndexedCoupon. As in C++ it is a class of its own and not a kind of
:class:`CappedFlooredCoupon`.

A kept rate does not ask the pricer. So when a capped coupon calculates its
caplet while its underlying coupon has kept its rate, the pricer is still that of
the coupon that asked last. C++ does the same.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.overnight_indexed_coupon_pricer import OvernightIndexedCouponPricer
from pquantlib.math.closeness import close_enough
from pquantlib.patterns.observer import observe
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.time.business_day_convention import BusinessDayConvention

if TYPE_CHECKING:
    from pquantlib.cashflows.coupon_pricer import FloatingRateCouponPricer
    from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
    from pquantlib.cashflows.rate_averaging import RateAveraging
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.swap_index import SwapIndex
    from pquantlib.termstructures.protocols import IborIndexProtocol
    from pquantlib.time.date import Date


class CappedFlooredCoupon(FloatingRateCoupon):
    """Floating coupon wrapped with a cap and/or floor.

    # C++ parity: ql/cashflows/capflooredcoupon.hpp:57-101 + .cpp:27-145.
    """

    def __init__(
        self,
        underlying: FloatingRateCoupon,
        cap: float | None = None,
        floor: float | None = None,
    ) -> None:
        # Copy every field off the underlying (C++ capflooredcoupon.cpp:30-43).
        super().__init__(
            underlying.date(),
            underlying.nominal(),
            underlying.accrual_start_date(),
            underlying.accrual_end_date(),
            underlying.fixing_days(),
            underlying.index(),
            underlying.gearing(),
            underlying.spread(),
            underlying.reference_period_start(),
            underlying.reference_period_end(),
            underlying.day_counter(),
            underlying.is_in_arrears(),
            underlying.ex_coupon_date(),
            underlying.fixing_convention(),
        )
        self._underlying: FloatingRateCoupon = underlying
        observe(self, underlying)
        self._is_capped: bool = False
        self._is_floored: bool = False
        self._cap: float = 0.0
        self._floor: float = 0.0
        # Sign-aware cap/floor storage (C++ capflooredcoupon.cpp:46-70).
        if self._gearing > 0.0:
            if cap is not None:
                self._is_capped = True
                self._cap = cap
            if floor is not None:
                self._floor = floor
                self._is_floored = True
        else:
            if cap is not None:
                self._floor = cap
                self._is_floored = True
            if floor is not None:
                self._is_capped = True
                self._cap = floor
        if self._is_capped and self._is_floored:
            assert cap is not None
            assert floor is not None
            qassert.require(
                cap >= floor,
                f"cap level ({cap:g}) less than floor level ({floor:g})",
            )

    # --- inspectors ----------------------------------------------------

    def underlying(self) -> FloatingRateCoupon:
        """# C++ parity: ``CappedFlooredCoupon::underlying``."""
        return self._underlying

    def is_capped(self) -> bool:
        """# C++ parity: ``CappedFlooredCoupon::isCapped`` (inline)."""
        return self._is_capped

    def is_floored(self) -> bool:
        """# C++ parity: ``CappedFlooredCoupon::isFloored`` (inline)."""
        return self._is_floored

    def cap(self) -> float | None:
        """User-visible cap (sign-aware).

        # C++ parity: ql/cashflows/capflooredcoupon.cpp:107-113.
        """
        if self._gearing > 0.0 and self._is_capped:
            return self._cap
        if self._gearing < 0.0 and self._is_floored:
            return self._floor
        return None

    def floor(self) -> float | None:
        """User-visible floor (sign-aware).

        # C++ parity: ql/cashflows/capflooredcoupon.cpp:115-121.
        """
        if self._gearing > 0.0 and self._is_floored:
            return self._floor
        if self._gearing < 0.0 and self._is_capped:
            return self._cap
        return None

    def effective_cap(self) -> float | None:
        """``(cap - spread) / gearing`` (or ``None`` if uncapped).

        # C++ parity: ql/cashflows/capflooredcoupon.cpp:123-128.
        """
        if self._is_capped:
            return (self._cap - self.spread()) / self.gearing()
        return None

    def effective_floor(self) -> float | None:
        """``(floor - spread) / gearing`` (or ``None`` if unfloored).

        # C++ parity: ql/cashflows/capflooredcoupon.cpp:130-135.
        """
        if self._is_floored:
            return (self._floor - self.spread()) / self.gearing()
        return None

    # --- pricer wiring -------------------------------------------------

    def set_pricer(self, pricer: FloatingRateCouponPricer | None) -> None:
        """Attach the pricer to both this coupon and the underlying.

        # C++ parity: ql/cashflows/capflooredcoupon.cpp:75-79.
        """
        super().set_pricer(pricer)
        self._underlying.set_pricer(pricer)

    # --- Observer interface --------------------------------------------

    def deep_update(self) -> None:
        """# C++ parity: ql/cashflows/capflooredcoupon.cpp:81-84."""
        self.update()
        self._underlying.deep_update()

    # --- Coupon interface ----------------------------------------------

    def _perform_calculations(self) -> None:
        """``swapletRate + floorletRate - capletRate``.

        # C++ parity: ql/cashflows/capflooredcoupon.cpp:86-96.
        """
        underlying_pricer = self._underlying.pricer()
        qassert.require(underlying_pricer is not None, "pricer not set")
        assert underlying_pricer is not None
        swaplet_rate = self._underlying.rate()
        floorlet_rate = 0.0
        if self._is_floored:
            eff_floor = self.effective_floor()
            assert eff_floor is not None
            floorlet_rate = underlying_pricer.floorlet_rate(eff_floor)
        caplet_rate = 0.0
        if self._is_capped:
            eff_cap = self.effective_cap()
            assert eff_cap is not None
            caplet_rate = underlying_pricer.caplet_rate(eff_cap)
        self._rate = swaplet_rate + floorlet_rate - caplet_rate

    def convexity_adjustment(self) -> float:
        """# C++ parity: ql/cashflows/capflooredcoupon.cpp:103-105."""
        return self._underlying.convexity_adjustment()

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(CappedFlooredCoupon, self, visitor):
            super().accept(visitor)


class CappedFlooredIborCoupon(CappedFlooredCoupon):
    """Capped/floored Ibor coupon.

    # C++ parity: ql/cashflows/capflooredcoupon.hpp:103-135 — builds an
    # ``IborCoupon`` underlying then wraps it with cap/floor.
    """

    def __init__(
        self,
        payment_date: Date,
        nominal: float,
        start_date: Date,
        end_date: Date,
        fixing_days: int | None,
        index: IborIndexProtocol,
        gearing: float = 1.0,
        spread: float = 0.0,
        cap: float | None = None,
        floor: float | None = None,
        ref_period_start: Date | None = None,
        ref_period_end: Date | None = None,
        day_counter: DayCounter | None = None,
        is_in_arrears: bool = False,
        ex_coupon_date: Date | None = None,
        fixing_convention: BusinessDayConvention = BusinessDayConvention.Preceding,
    ) -> None:
        from pquantlib.cashflows.ibor_coupon import IborCoupon  # noqa: PLC0415

        underlying = IborCoupon(
            payment_date,
            nominal,
            start_date,
            end_date,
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
        super().__init__(underlying, cap, floor)

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(CappedFlooredIborCoupon, self, visitor):
            super().accept(visitor)


class CappedFlooredCmsCoupon(CappedFlooredCoupon):
    """Capped/floored CMS coupon.

    # C++ parity: ql/cashflows/capflooredcoupon.hpp:137-169 — builds a
    # ``CmsCoupon`` underlying (W12-A) then wraps it with cap/floor.

    .. note:: cap/floor pricing of CMS coupons requires a CMS optionlet pricer
       (a Hagan-replication caplet/floorlet), which the
       :class:`~pquantlib.cashflows.cms_coupon_pricer.CmsCouponPricer` base does
       not provide. The uncapped path (cap=floor=None) prices via the Hagan CMS
       swaplet rate; the capped path needs a pricer implementing
       ``caplet_rate`` / ``floorlet_rate``.
    """

    def __init__(
        self,
        payment_date: Date,
        nominal: float,
        start_date: Date,
        end_date: Date,
        fixing_days: int | None,
        swap_index: SwapIndex,
        gearing: float = 1.0,
        spread: float = 0.0,
        cap: float | None = None,
        floor: float | None = None,
        ref_period_start: Date | None = None,
        ref_period_end: Date | None = None,
        day_counter: DayCounter | None = None,
        is_in_arrears: bool = False,
        ex_coupon_date: Date | None = None,
        fixing_convention: BusinessDayConvention = BusinessDayConvention.Preceding,
    ) -> None:
        from pquantlib.cashflows.cms_coupon import CmsCoupon  # noqa: PLC0415

        underlying = CmsCoupon(
            payment_date,
            nominal,
            start_date,
            end_date,
            fixing_days,
            swap_index,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            is_in_arrears,
            ex_coupon_date,
            fixing_convention,
        )
        super().__init__(underlying, cap, floor)

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(CappedFlooredCmsCoupon, self, visitor):
            super().accept(visitor)


class CappedFlooredOvernightIndexedCoupon(FloatingRateCoupon):
    """Overnight-indexed coupon with a cap and/or floor.

    ``daily_cap_floor`` limits each daily rate instead of the rate of the whole
    period. ``naked_option`` leaves the option only, without the coupon itself.

    The coupon needs a pricer of its own, a Black one if there is a cap or a
    floor; the underlying keeps the one it has. ``set_coupon_pricer`` sets both.

    # C++ parity: ql/cashflows/overnightindexedcoupon.hpp:144-208 + .cpp:268-425.
    """

    def __init__(
        self,
        underlying: OvernightIndexedCoupon,
        cap: float | None = None,
        floor: float | None = None,
        naked_option: bool = False,
        daily_cap_floor: bool = False,
    ) -> None:
        # C++ does not copy the underlying's ex-coupon date.
        super().__init__(
            underlying.date(),
            underlying.nominal(),
            underlying.accrual_start_date(),
            underlying.accrual_end_date(),
            underlying.fixing_days(),
            underlying.index(),
            underlying.gearing(),
            underlying.spread(),
            underlying.reference_period_start(),
            underlying.reference_period_end(),
            underlying.day_counter(),
        )
        qassert.require(
            not underlying.compound_spread_daily() or close_enough(underlying.gearing(), 1.0),
            "CappedFlooredOvernightIndexedCoupon: if include spread = true, only a gearing 1.0 is "
            "allowed - scale the notional in this case instead.",
        )
        self._underlying: OvernightIndexedCoupon = underlying
        observe(self, underlying)
        self._naked_option: bool = naked_option
        self._daily_cap_floor: bool = daily_cap_floor
        # A negative gearing turns a cap on the coupon into a floor on the
        # fixings. The daily limits are on the fixings to begin with.
        swapped = not daily_cap_floor and self._gearing <= 0.0
        self._cap: float | None = floor if swapped else cap
        self._floor: float | None = cap if swapped else floor
        self._effective_caplet_volatility: float | None = None
        self._effective_floorlet_volatility: float | None = None
        # C++ compares with the level it was given, not with the stored one, so
        # nothing is checked when the two have been swapped.
        if not swapped and cap is not None and floor is not None:
            qassert.require(cap >= floor, f"cap level ({cap:g}) less than floor level ({floor:g})")
        if naked_option:
            # the option never asks the coupon for its rate, so the coupon would not pass on a change
            underlying.always_forward_notifications()

    # --- Observer / LazyObject interface -------------------------------

    def always_forward_notifications(self) -> None:
        """# C++ parity: ``alwaysForwardNotifications()`` (overnightindexedcoupon.cpp:303-306)."""
        super().always_forward_notifications()
        self._underlying.always_forward_notifications()

    def deep_update(self) -> None:
        """# C++ parity: ``deepUpdate()`` (overnightindexedcoupon.cpp:308-311)."""
        self.update()
        self._underlying.deep_update()

    # --- inspectors ----------------------------------------------------

    def underlying(self) -> OvernightIndexedCoupon:
        """# C++ parity: ``underlying()`` (overnightindexedcoupon.hpp:193)."""
        return self._underlying

    def naked_option(self) -> bool:
        """# C++ parity: ``nakedOption()`` (overnightindexedcoupon.hpp:194)."""
        return self._naked_option

    def daily_cap_floor(self) -> bool:
        """# C++ parity: ``dailyCapFloor()`` (overnightindexedcoupon.hpp:195)."""
        return self._daily_cap_floor

    def compound_spread_daily(self) -> bool:
        """# C++ parity: ``compoundSpreadDaily()`` (overnightindexedcoupon.hpp:196)."""
        return self._underlying.compound_spread_daily()

    def averaging_method(self) -> RateAveraging:
        """# C++ parity: ``averagingMethod()`` (overnightindexedcoupon.hpp:198)."""
        return self._underlying.averaging_method()

    def is_capped(self) -> bool:
        """Whether the fixings are capped, after the swap for a negative gearing."""
        return self._cap is not None

    def is_floored(self) -> bool:
        """Whether the fixings are floored, after the swap for a negative gearing."""
        return self._floor is not None

    def cap(self) -> float | None:
        """# C++ parity: ``cap()`` (overnightindexedcoupon.cpp:337)."""
        return self._cap if self._gearing > 0.0 else self._floor

    def floor(self) -> float | None:
        """# C++ parity: ``floor()`` (overnightindexedcoupon.cpp:339)."""
        return self._floor if self._gearing > 0.0 else self._cap

    def effective_cap(self) -> float | None:
        """The cap as a strike for the index fixings; ``None`` if uncapped.

        # C++ parity: ``effectiveCap()`` (overnightindexedcoupon.cpp:348-385).
        """
        if self._cap is None:
            return None
        underlying = self._underlying
        if self._daily_cap_floor:
            return self._cap - underlying.spread() if underlying.compound_spread_daily() else self._cap
        if underlying.compound_spread_daily():
            return self._cap / self.gearing() - underlying.effective_spread()
        return (self._cap - underlying.effective_spread()) / self.gearing()

    def effective_floor(self) -> float | None:
        """The floor as a strike for the index fixings; ``None`` if unfloored.

        # C++ parity: ``effectiveFloor()`` (overnightindexedcoupon.cpp:387-403).
        """
        if self._floor is None:
            return None
        underlying = self._underlying
        if self._daily_cap_floor:
            return self._floor - underlying.spread() if underlying.compound_spread_daily() else self._floor
        if underlying.compound_spread_daily():
            return self._floor - underlying.effective_spread()
        return (self._floor - underlying.effective_spread()) / self.gearing()

    def effective_caplet_volatility(self) -> float | None:
        """The volatility the cap was priced with; ``None`` if none was needed.

        # C++ parity: ``effectiveCapletVolatility()`` (overnightindexedcoupon.cpp:405-408).
        """
        self.calculate()
        return self._effective_caplet_volatility

    def effective_floorlet_volatility(self) -> float | None:
        """# C++ parity: ``effectiveFloorletVolatility()`` (overnightindexedcoupon.cpp:410-413)."""
        self.calculate()
        return self._effective_floorlet_volatility

    def fixing_date(self) -> Date:
        """The underlying's fixing date — the last of its daily fixings.

        # C++ parity: ``fixingDate()`` (overnightindexedcoupon.hpp:170).
        """
        return self._underlying.fixing_date()

    # --- pricing ---------------------------------------------------------

    def set_pricer(self, pricer: FloatingRateCouponPricer | None) -> None:
        """Set this coupon's pricer; the underlying keeps its own.

        # C++ parity: ``setPricer`` (overnightindexedcoupon.cpp:423-427).
        """
        qassert.require(
            isinstance(pricer, OvernightIndexedCouponPricer),
            "The pricer is required to be an instance of OvernightIndexedCouponPricer",
        )
        super().set_pricer(pricer)

    def _overnight_pricer(self) -> OvernightIndexedCouponPricer:
        pricer = self._pricer
        qassert.require(
            isinstance(pricer, OvernightIndexedCouponPricer),
            "coupon pricer not an instance of OvernightIndexedCouponPricer",
        )
        assert isinstance(pricer, OvernightIndexedCouponPricer)
        return pricer

    def _perform_calculations(self) -> None:
        """``swaplet rate + floorlet rate - caplet rate``.

        A naked cap is a long position in the caplet, so its sign changes.

        # C++ parity: ``performCalculations`` (overnightindexedcoupon.cpp:314-335).
        """
        qassert.require(self._underlying.pricer() is not None, "underlying coupon pricer not set")
        rate = 0.0 if self._naked_option else self._underlying.rate()
        pricer = self._overnight_pricer()
        if self.is_capped() or self.is_floored():
            pricer.initialize(self)
        effective_floor = self.effective_floor()
        if effective_floor is not None:
            rate += pricer.floorlet_rate(effective_floor, self._daily_cap_floor)
        effective_cap = self.effective_cap()
        if effective_cap is not None:
            caplet_rate = pricer.caplet_rate(effective_cap, self._daily_cap_floor)
            rate -= -caplet_rate if self._naked_option and effective_floor is None else caplet_rate
        self._rate = rate
        self._effective_caplet_volatility = pricer.effective_caplet_volatility()
        self._effective_floorlet_volatility = pricer.effective_floorlet_volatility()

    def convexity_adjustment(self) -> float:
        """# C++ parity: ``convexityAdjustment()`` (overnightindexedcoupon.cpp:346)."""
        return self._underlying.convexity_adjustment()

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(CappedFlooredOvernightIndexedCoupon, self, visitor):
            super().accept(visitor)


__all__ = [
    "CappedFlooredCmsCoupon",
    "CappedFlooredCoupon",
    "CappedFlooredIborCoupon",
    "CappedFlooredOvernightIndexedCoupon",
]
