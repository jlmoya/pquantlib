"""DigitalCmsSpreadCoupon + DigitalCmsSpreadLeg.

# C++ parity: ql/experimental/coupons/digitalcmsspreadcoupon.{hpp,cpp} (v1.43).

:class:`DigitalCmsSpreadCoupon` is a
:class:`~pquantlib.cashflows.digital_coupon.DigitalCoupon` over a
:class:`~pquantlib.cashflows.cms_spread_coupon.CmsSpreadCoupon`: a CMS-spread
coupon carrying a digital call and/or put on the spread, valued by call/put-
spread replication.

:class:`DigitalCmsSpreadLeg` is the chained builder; its ``operator Leg()``
forwards to :func:`~pquantlib.cashflows.cash_flow_vectors.floating_digital_leg`.

# C++ parity divergences:
# - The C++ builder is consumed via an implicit ``operator Leg()``; Python
#   finishes the chain with :meth:`DigitalCmsSpreadLeg.leg` (or ``__call__``).
# - C++ ``DigitalCmsSpreadLeg`` performs no null-index check (unlike
#   ``CmsSpreadLeg``); the Python type annotation carries that guarantee.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib.cashflows import cash_flow_vectors as cfv
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cms_spread_coupon import CmsSpreadCoupon
from pquantlib.cashflows.digital_coupon import DigitalCoupon
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.position import PositionType
from pquantlib.time.business_day_convention import BusinessDayConvention

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
    from pquantlib.cashflows.replication import DigitalReplication
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
    from pquantlib.time.schedule import Schedule


class DigitalCmsSpreadCoupon(DigitalCoupon):
    """CMS-spread coupon with an embedded digital call/put.

    # C++ parity: ql/experimental/coupons/digitalcmsspreadcoupon.hpp:34-53 +
    # .cpp:26-49 — a pure delegation to ``DigitalCoupon``.
    """

    def __init__(
        self,
        underlying: CmsSpreadCoupon,
        call_strike: float | None = None,
        call_position: PositionType = PositionType.Long,
        is_call_atm_included: bool = False,
        call_digital_payoff: float | None = None,
        put_strike: float | None = None,
        put_position: PositionType = PositionType.Long,
        is_put_atm_included: bool = False,
        put_digital_payoff: float | None = None,
        replication: DigitalReplication | None = None,
        naked_option: bool = False,
    ) -> None:
        super().__init__(
            underlying,
            call_strike,
            call_position,
            is_call_atm_included,
            call_digital_payoff,
            put_strike,
            put_position,
            is_put_atm_included,
            put_digital_payoff,
            replication,
            naked_option,
        )

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(DigitalCmsSpreadCoupon, self, visitor):
            super().accept(visitor)


class DigitalCmsSpreadLeg:
    """Chained builder for a sequence of digital CMS-spread coupons.

    # C++ parity: ql/experimental/coupons/digitalcmsspreadcoupon.hpp:57-105 +
    # .cpp:52-202, whose ``operator Leg()`` calls
    # ``FloatingDigitalLeg<SwapSpreadIndex, CmsSpreadCoupon,
    # DigitalCmsSpreadCoupon>`` (cashflowvectors.hpp:221-313).

    Usage mirrors the C++ chain, finished with :meth:`leg`::

        leg = (DigitalCmsSpreadLeg(schedule, index)
               .with_notionals(1.0e6)
               .with_call_strikes(0.005)
               .with_call_payoffs(0.03)
               .leg())
    """

    def __init__(self, schedule: Schedule, index: SwapSpreadIndex) -> None:
        self._schedule: Schedule = schedule
        self._index: SwapSpreadIndex = index
        self._notionals: list[float] = []
        self._payment_day_counter: DayCounter | None = None
        self._payment_adjustment: BusinessDayConvention = BusinessDayConvention.Following
        self._fixing_days: list[int] = []
        self._gearings: list[float] = []
        self._spreads: list[float] = []
        self._in_arrears: bool = False
        self._call_strikes: list[float | None] = []
        self._call_payoffs: list[float | None] = []
        self._long_call_option: PositionType = PositionType.Long
        self._call_atm: bool = False
        self._put_strikes: list[float | None] = []
        self._put_payoffs: list[float | None] = []
        self._long_put_option: PositionType = PositionType.Long
        self._put_atm: bool = False
        self._replication: DigitalReplication | None = None
        # C++ parity note: ``DigitalCmsSpreadLeg::nakedOption_`` has NO default
        # member initialiser (digitalcmsspreadcoupon.hpp:104) and the
        # constructor does not assign it (.cpp:52-54), so a leg on which
        # ``withNakedOption()`` is never called reads an indeterminate bool —
        # undefined behaviour. Every other member of the class is initialised,
        # so the omission is plainly accidental and ``false`` is the intended
        # value (it is also the default of every ``withNakedOption`` overload
        # and of the ``DigitalCoupon`` constructor). The same defect is in
        # ``DigitalIborLeg`` (digitaliborcoupon.hpp:106) and ``DigitalCmsLeg``
        # (digitalcmscoupon.hpp:106). PQuantLib initialises it to False rather
        # than reproducing UB.
        self._naked_option: bool = False

    # --- chained setters (C++ digitalcmsspreadcoupon.cpp:56-190) ----------

    def with_notionals(self, notionals: float | Sequence[float]) -> DigitalCmsSpreadLeg:
        self._notionals = cfv.as_float_list(notionals)
        return self

    def with_payment_day_counter(self, day_counter: DayCounter) -> DigitalCmsSpreadLeg:
        self._payment_day_counter = day_counter
        return self

    def with_payment_adjustment(
        self, convention: BusinessDayConvention
    ) -> DigitalCmsSpreadLeg:
        self._payment_adjustment = convention
        return self

    def with_fixing_days(self, fixing_days: int | Sequence[int]) -> DigitalCmsSpreadLeg:
        self._fixing_days = cfv.as_int_list(fixing_days)
        return self

    def with_gearings(self, gearings: float | Sequence[float]) -> DigitalCmsSpreadLeg:
        self._gearings = cfv.as_float_list(gearings)
        return self

    def with_spreads(self, spreads: float | Sequence[float]) -> DigitalCmsSpreadLeg:
        self._spreads = cfv.as_float_list(spreads)
        return self

    def in_arrears(self, flag: bool = True) -> DigitalCmsSpreadLeg:
        self._in_arrears = flag
        return self

    def with_call_strikes(
        self, strikes: float | None | Sequence[float | None]
    ) -> DigitalCmsSpreadLeg:
        self._call_strikes = cfv.as_optional_list(strikes)
        return self

    def with_long_call_option(self, position: PositionType) -> DigitalCmsSpreadLeg:
        self._long_call_option = position
        return self

    def with_call_atm(self, flag: bool = True) -> DigitalCmsSpreadLeg:
        self._call_atm = flag
        return self

    def with_call_payoffs(
        self, payoffs: float | None | Sequence[float | None]
    ) -> DigitalCmsSpreadLeg:
        self._call_payoffs = cfv.as_optional_list(payoffs)
        return self

    def with_put_strikes(
        self, strikes: float | None | Sequence[float | None]
    ) -> DigitalCmsSpreadLeg:
        self._put_strikes = cfv.as_optional_list(strikes)
        return self

    def with_long_put_option(self, position: PositionType) -> DigitalCmsSpreadLeg:
        self._long_put_option = position
        return self

    def with_put_atm(self, flag: bool = True) -> DigitalCmsSpreadLeg:
        self._put_atm = flag
        return self

    def with_put_payoffs(
        self, payoffs: float | None | Sequence[float | None]
    ) -> DigitalCmsSpreadLeg:
        self._put_payoffs = cfv.as_optional_list(payoffs)
        return self

    def with_replication(self, replication: DigitalReplication) -> DigitalCmsSpreadLeg:
        self._replication = replication
        return self

    def with_naked_option(self, naked_option: bool = True) -> DigitalCmsSpreadLeg:
        self._naked_option = naked_option
        return self

    # --- operator Leg() ---------------------------------------------------

    def __call__(self) -> list[CashFlow]:
        """Sugar for :meth:`leg` — the C++ ``operator Leg() const``."""
        return self.leg()

    def _make_underlying(self, spec: cfv.FloatingCouponSpec) -> CmsSpreadCoupon:
        return CmsSpreadCoupon(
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
            self._payment_day_counter,
            self._in_arrears,
        )

    def _make_digital(
        self,
        underlying: FloatingRateCoupon,
        call_strike: float | None,
        call_payoff: float | None,
        put_strike: float | None,
        put_payoff: float | None,
    ) -> CashFlow:
        assert isinstance(underlying, CmsSpreadCoupon)
        return DigitalCmsSpreadCoupon(
            underlying,
            call_strike,
            self._long_call_option,
            self._call_atm,
            call_payoff,
            put_strike,
            self._long_put_option,
            self._put_atm,
            put_payoff,
            self._replication,
            self._naked_option,
        )

    def leg(self) -> list[CashFlow]:
        """Build the leg.

        # C++ parity: ``DigitalCmsSpreadLeg::operator Leg()`` (digitalcmsspreadcoupon.cpp:192-202).
        """
        return cfv.floating_digital_leg(
            self._schedule,
            self._notionals,
            self._index.fixing_days(),
            self._payment_day_counter,
            self._payment_adjustment,
            self._fixing_days,
            self._gearings,
            self._spreads,
            self._call_strikes,
            self._call_payoffs,
            self._put_strikes,
            self._put_payoffs,
            self._make_underlying,
            self._make_digital,
        )


__all__ = ["DigitalCmsSpreadCoupon", "DigitalCmsSpreadLeg"]
