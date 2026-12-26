"""CappedFlooredCmsSpreadCoupon + CmsSpreadLeg.

# C++ parity: ql/experimental/coupons/cmsspreadcoupon.{hpp,cpp} (v1.43).

:class:`CappedFlooredCmsSpreadCoupon` is a
:class:`~pquantlib.cashflows.capped_floored_coupon.CappedFlooredCoupon` over a
:class:`~pquantlib.cashflows.cms_spread_coupon.CmsSpreadCoupon` — the C++ class
is a single delegating constructor (cmsspreadcoupon.hpp:73-94) and nothing else.

:class:`CmsSpreadLeg` is the chained builder; its ``operator Leg()`` forwards to
:func:`~pquantlib.cashflows.cash_flow_vectors.floating_leg`.

# C++ parity divergences:
# - The C++ builder is consumed via an implicit ``operator Leg()``
#   (``Leg leg = CmsSpreadLeg(...).withNotionals(...);``). Python has no
#   implicit conversion, so the chain is finished with :meth:`CmsSpreadLeg.leg`
#   (also available as ``__call__``, matching
#   :class:`~pquantlib.time.schedule.MakeSchedule`).
# - C++ ``CmsSpreadLeg``'s constructor does ``QL_REQUIRE(swapSpreadIndex_,
#   "no index provided")`` because ``ext::shared_ptr`` can be null. The Python
#   equivalent of that guarantee is the parameter's type annotation, so no
#   runtime check is duplicated here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib.cashflows import cash_flow_vectors as cfv
from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cms_spread_coupon import CmsSpreadCoupon
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.time.business_day_convention import BusinessDayConvention

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
    from pquantlib.time.date import Date
    from pquantlib.time.schedule import Schedule


class CappedFlooredCmsSpreadCoupon(CappedFlooredCoupon):
    """Capped and/or floored CMS-spread coupon.

    # C++ parity: ql/experimental/coupons/cmsspreadcoupon.hpp:71-103 — builds a
    # ``CmsSpreadCoupon`` underlying, then wraps it with cap/floor.

    .. note:: The sign-aware cap/floor swap lives in the
       :class:`~pquantlib.cashflows.capped_floored_coupon.CappedFlooredCoupon`
       base: with ``gearing < 0`` the constructor's ``cap`` becomes the stored
       floor and vice versa, so ``cap()`` / ``floor()`` do not echo the
       constructor arguments back.
    """

    def __init__(
        self,
        payment_date: Date,
        nominal: float,
        start_date: Date,
        end_date: Date,
        fixing_days: int | None,
        index: SwapSpreadIndex,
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
        underlying = CmsSpreadCoupon(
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

    def swap_spread_index(self) -> SwapSpreadIndex:
        """The underlying coupon's ``SwapSpreadIndex``."""
        underlying = self._underlying
        assert isinstance(underlying, CmsSpreadCoupon)
        return underlying.swap_spread_index()

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(CappedFlooredCmsSpreadCoupon, self, visitor):
            super().accept(visitor)


class CmsSpreadLeg:
    """Chained builder for a sequence of (capped/floored) CMS-spread coupons.

    # C++ parity: ql/experimental/coupons/cmsspreadcoupon.hpp:105-137 +
    # .cpp:48-145, whose ``operator Leg()`` calls
    # ``FloatingLeg<SwapSpreadIndex, CmsSpreadCoupon,
    # CappedFlooredCmsSpreadCoupon>`` (cashflowvectors.hpp:60-219) with
    # ``paymentLag = 0``, an empty payment calendar, no ex-coupon period and
    # ``fixingConvention = Preceding``.

    Usage mirrors the C++ chain, finished with :meth:`leg`::

        leg = (CmsSpreadLeg(schedule, index)
               .with_notionals(1.0e6)
               .with_payment_day_counter(Actual360())
               .with_caps(0.008)
               .leg())
    """

    def __init__(self, schedule: Schedule, swap_spread_index: SwapSpreadIndex) -> None:
        self._schedule: Schedule = schedule
        self._swap_spread_index: SwapSpreadIndex = swap_spread_index
        self._notionals: list[float] = []
        self._payment_day_counter: DayCounter | None = None
        self._payment_adjustment: BusinessDayConvention = BusinessDayConvention.Following
        self._fixing_days: list[int] = []
        self._gearings: list[float] = []
        self._spreads: list[float] = []
        self._caps: list[float | None] = []
        self._floors: list[float | None] = []
        self._in_arrears: bool = False
        self._zero_payments: bool = False

    # --- chained setters (C++ cmsspreadcoupon.cpp:53-137) ------------------

    def with_notionals(self, notionals: float | Sequence[float]) -> CmsSpreadLeg:
        self._notionals = cfv.as_float_list(notionals)
        return self

    def with_payment_day_counter(self, day_counter: DayCounter) -> CmsSpreadLeg:
        self._payment_day_counter = day_counter
        return self

    def with_payment_adjustment(self, convention: BusinessDayConvention) -> CmsSpreadLeg:
        self._payment_adjustment = convention
        return self

    def with_fixing_days(self, fixing_days: int | Sequence[int]) -> CmsSpreadLeg:
        self._fixing_days = cfv.as_int_list(fixing_days)
        return self

    def with_gearings(self, gearings: float | Sequence[float]) -> CmsSpreadLeg:
        self._gearings = cfv.as_float_list(gearings)
        return self

    def with_spreads(self, spreads: float | Sequence[float]) -> CmsSpreadLeg:
        self._spreads = cfv.as_float_list(spreads)
        return self

    def with_caps(self, caps: float | None | Sequence[float | None]) -> CmsSpreadLeg:
        self._caps = cfv.as_optional_list(caps)
        return self

    def with_floors(self, floors: float | None | Sequence[float | None]) -> CmsSpreadLeg:
        self._floors = cfv.as_optional_list(floors)
        return self

    def in_arrears(self, flag: bool = True) -> CmsSpreadLeg:
        self._in_arrears = flag
        return self

    def with_zero_payments(self, flag: bool = True) -> CmsSpreadLeg:
        self._zero_payments = flag
        return self

    # --- operator Leg() ---------------------------------------------------

    def __call__(self) -> list[CashFlow]:
        """Sugar for :meth:`leg` — the C++ ``operator Leg() const``."""
        return self.leg()

    def _make_coupon(self, spec: cfv.FloatingCouponSpec) -> CashFlow:
        if spec.cap is None and spec.floor is None:
            return CmsSpreadCoupon(
                spec.payment_date,
                spec.nominal,
                spec.accrual_start_date,
                spec.accrual_end_date,
                spec.fixing_days,
                self._swap_spread_index,
                spec.gearing,
                spec.spread,
                spec.ref_period_start,
                spec.ref_period_end,
                self._payment_day_counter,
                self._in_arrears,
                spec.ex_coupon_date,
            )
        return CappedFlooredCmsSpreadCoupon(
            spec.payment_date,
            spec.nominal,
            spec.accrual_start_date,
            spec.accrual_end_date,
            spec.fixing_days,
            self._swap_spread_index,
            spec.gearing,
            spec.spread,
            spec.cap,
            spec.floor,
            spec.ref_period_start,
            spec.ref_period_end,
            self._payment_day_counter,
            self._in_arrears,
            spec.ex_coupon_date,
        )

    def leg(self) -> list[CashFlow]:
        """Build the leg.

        # C++ parity: ``CmsSpreadLeg::operator Leg()`` (cmsspreadcoupon.cpp:139-145).
        """
        return cfv.floating_leg(
            self._schedule,
            self._notionals,
            self._swap_spread_index.fixing_days(),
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
        )


__all__ = ["CappedFlooredCmsSpreadCoupon", "CmsSpreadLeg"]
