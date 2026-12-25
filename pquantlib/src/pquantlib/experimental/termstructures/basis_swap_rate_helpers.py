"""Basis-swap rate helpers — ibor/ibor + overnight/ibor tenor-basis swaps.

# C++ parity: ql/experimental/termstructures/basisswapratehelpers.{hpp,cpp} (v1.43).

Two helpers for bootstrapping a forecast curve from quoted tenor-basis
swaps. In both the swap pays ``baseIndex + basis`` and receives
``otherIndex``.

* :class:`IborIborBasisSwapRateHelper` — both legs are ibor. Choose
  which forecast curve to bootstrap via ``bootstrap_base_curve``: when
  True the base-index curve is solved-for (the other index needs an
  existing forecast curve); when False the other-index curve is
  solved-for. An exogenous discount curve is required.
* :class:`OvernightIborBasisSwapRateHelper` — the base leg is overnight,
  the other leg ibor. Bootstraps the ibor (other) forecast curve; the
  overnight (base) index needs an existing forecast curve. If no discount
  curve is supplied, the bootstrapped curve discounts both legs.

``implied_quote`` is the basis (in absolute rate, e.g. 0.0010) that zeroes
the swap NPV.

C++ links a handle to the curve being bootstrapped; here the swap is built
again on that curve, as in ``SwapRateHelper``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, final

from pquantlib import qassert
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.instruments.swap import BASIS_POINT, Leg, Swap
from pquantlib.math.ieee import divide
from pquantlib.patterns.observer import observe
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.bootstrap_helper import PillarChoice, RelativeDateBootstrapHelper
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.indexes.overnight_index import OvernightIndex
    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.period import Period


class _BasisSwapRateHelper(RelativeDateBootstrapHelper["YieldTermStructureProtocol"], ABC):
    """What the two helpers share. A subclass builds the legs and names the discount curve."""

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> None:
        super().__init__(basis)
        self._tenor: Period = tenor
        self._settlement_days: int = settlement_days
        self._calendar: Calendar = calendar
        self._convention: BusinessDayConvention = convention
        self._end_of_month: bool = end_of_month
        self._swap: Swap

    @abstractmethod
    def _make_legs(self) -> tuple[Leg, Leg]:
        """The base leg and the other leg."""

    @abstractmethod
    def _discount_curve(self) -> YieldTermStructureProtocol | None:
        """The curve for both legs; ``None`` as long as it is the missing one to bootstrap."""

    def _schedule(self, tenor: Period) -> Schedule:
        assert self._earliest_date is not None
        assert self._maturity_date is not None
        return (
            MakeSchedule()
            .from_date(self._earliest_date)
            .to(self._maturity_date)
            .with_tenor(tenor)
            .with_calendar(self._calendar)
            .with_convention(self._convention)
            .with_end_of_month(self._end_of_month)
            .forwards()
            .build()
        )

    def _make_swap(self) -> Swap:
        swap = Swap.from_legs(*self._make_legs())
        curve = self._discount_curve()
        if curve is not None:
            swap.set_pricing_engine(DiscountingSwapEngine(curve))
        return swap

    def _initialize_dates(self) -> None:
        self._earliest_date = self._calendar.advance(
            self._today(), self._settlement_days, TimeUnit.Days, BusinessDayConvention.Following
        )
        self._maturity_date = self._calendar.advance(
            self._earliest_date, self._tenor.length, self._tenor.units, self._convention
        )
        self._swap = self._make_swap()
        # an overnight coupon needs no fixing beyond its own period
        last_coupons = [leg[-1] for leg in self._swap.legs()]
        self._latest_relevant_date = max(
            self._maturity_date, *(c.fixing_end_date() for c in last_coupons if isinstance(c, IborCoupon))
        )
        self._apply_pillar_choice(PillarChoice.LastRelevantDate)

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        relinked = ts is not self._term_structure
        super().set_term_structure(ts)
        if relinked:
            self._swap = self._make_swap()

    def implied_quote(self) -> float:
        qassert.require(self._term_structure is not None, "term structure not set")
        # The curve may have changed without a notification.
        self._swap.deep_update()
        return -divide(self._swap.npv(), self._swap.leg_bps(0)) * BASIS_POINT

    def swap(self) -> Swap:
        """The underlying basis swap."""
        return self._swap


@final
class IborIborBasisSwapRateHelper(_BasisSwapRateHelper):
    """Rate helper bootstrapping over ibor-ibor basis swaps.

    # C++ parity: ``class IborIborBasisSwapRateHelper :
    # public RelativeDateRateHelper`` in basisswapratehelpers.hpp:41-75.
    """

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        base_index: IborIndex,
        other_index: IborIndex,
        discount_handle: YieldTermStructureProtocol,
        bootstrap_base_curve: bool,
    ) -> None:
        super().__init__(basis, tenor, settlement_days, calendar, convention, end_of_month)
        # The index whose curve is bootstrapped must not bring one of its own.
        self._base_index: IborIndex = base_index.clone(None) if bootstrap_base_curve else base_index
        self._other_index: IborIndex = other_index if bootstrap_base_curve else other_index.clone(None)
        self._discount_handle: YieldTermStructureProtocol = discount_handle
        self._bootstrap_base_curve: bool = bootstrap_base_curve
        observe(self, self._base_index)
        observe(self, self._other_index)
        observe(self, discount_handle)
        self._initialize_dates_at_construction()

    def _discount_curve(self) -> YieldTermStructureProtocol:
        return self._discount_handle

    def _make_legs(self) -> tuple[Leg, Leg]:
        base_index, other_index = self._base_index, self._other_index
        if self._bootstrap_base_curve:
            base_index = base_index.clone(self._term_structure)
        else:
            other_index = other_index.clone(self._term_structure)
        return (
            IborLeg(self._schedule(base_index.tenor()), base_index).with_notionals(100.0).build(),
            IborLeg(self._schedule(other_index.tenor()), other_index).with_notionals(100.0).build(),
        )


@final
class OvernightIborBasisSwapRateHelper(_BasisSwapRateHelper):
    """Rate helper bootstrapping over overnight-ibor basis swaps.

    # C++ parity: ``class OvernightIborBasisSwapRateHelper :
    # public RelativeDateRateHelper`` in basisswapratehelpers.hpp:85-117.
    """

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        base_index: OvernightIndex,
        other_index: IborIndex,
        discount_handle: YieldTermStructureProtocol | None = None,
    ) -> None:
        super().__init__(basis, tenor, settlement_days, calendar, convention, end_of_month)
        self._base_index: OvernightIndex = base_index
        self._other_index: IborIndex = other_index.clone(None)
        self._discount_handle: YieldTermStructureProtocol | None = discount_handle
        observe(self, base_index)
        observe(self, self._other_index)
        observe(self, discount_handle)
        self._initialize_dates_at_construction()

    def _discount_curve(self) -> YieldTermStructureProtocol | None:
        return self._discount_handle if self._discount_handle is not None else self._term_structure

    def _make_legs(self) -> tuple[Leg, Leg]:
        schedule = self._schedule(self._other_index.tenor())
        return (
            OvernightLeg(schedule, self._base_index).with_notionals(100.0).build(),
            IborLeg(schedule, self._other_index.clone(self._term_structure)).with_notionals(100.0).build(),
        )


__all__ = ["IborIborBasisSwapRateHelper", "OvernightIborBasisSwapRateHelper"]
