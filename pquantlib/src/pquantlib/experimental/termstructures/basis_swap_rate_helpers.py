"""Basis-swap rate helpers: ibor/ibor, overnight/ibor and overnight/overnight.

# C++ parity: ql/experimental/termstructures/basisswapratehelpers.{hpp,cpp} (v1.44.1).

Three helpers for bootstrapping a forecast curve from quoted basis swaps. In each the swap pays
``base_index + basis`` and receives ``other_index``, and ``bootstrap_base_curve`` says which of the two curves is
bootstrapped. The other index must have a forecast curve.

* :class:`IborIborBasisSwapRateHelper` needs an exogenous discount curve.
* :class:`OvernightIborBasisSwapRateHelper` and :class:`OvernightOvernightBasisSwapRateHelper` discount on the curve
  being bootstrapped, unless they are given another one.

``implied_quote`` is the basis (in absolute rate, e.g. 0.0010) that zeroes the swap NPV.

C++ links a handle to the curve being bootstrapped; here the swap is built again on that curve, as in
``SwapRateHelper``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING, final

from pquantlib import qassert
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon, OvernightLeg
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.swap import BASIS_POINT, Leg, Swap
from pquantlib.math.ieee import divide
from pquantlib.patterns.observer import observe, unobserved
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.bootstrap_helper import PillarChoice, RelativeDateBootstrapHelper
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.time.calendar import Calendar
    from pquantlib.time.date import Date


def _require_no_stubs(selection: StubIndexSelection) -> None:
    """The candidates keep their own forecast curves, so they cannot track the one being bootstrapped."""
    qassert.require(
        selection.empty(),
        "stub index conventions are not supported on the leg whose forecast curve is being bootstrapped",
    )


def _last_fixing_end(cash_flow: CashFlow) -> Date:
    """The end of the period of the last fixing of a coupon."""
    if isinstance(cash_flow, OvernightIndexedCoupon):
        index = cash_flow.index()
        assert isinstance(index, OvernightIndex)
        return index.maturity_date(index.value_date(cash_flow.fixing_date()))
    assert isinstance(cash_flow, IborCoupon)
    return cash_flow.fixing_end_date()


def _accrual_end(cash_flow: CashFlow) -> Date:
    assert isinstance(cash_flow, Coupon)
    return cash_flow.accrual_end_date()


class _BasisSwapRateHelper(RelativeDateBootstrapHelper["YieldTermStructureProtocol"], ABC):
    """What the helpers share. A subclass builds the legs and names the discount curve."""

    #: The leg that the basis is quoted on.
    _basis_leg: int = 0

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        discount_handle: YieldTermStructureProtocol | None,
        bootstrap_base_curve: bool,
        payment_lag: int,
        rule: DateGeneration,
    ) -> None:
        super().__init__(basis)
        self._tenor: Period = tenor
        self._settlement_days: int = settlement_days
        self._calendar: Calendar = calendar
        self._convention: BusinessDayConvention = convention
        self._end_of_month: bool = end_of_month
        self._discount_handle: YieldTermStructureProtocol | None = discount_handle
        self._bootstrap_base_curve: bool = bootstrap_base_curve
        self._payment_lag: int = payment_lag
        self._rule: DateGeneration = rule
        self._swap: Swap
        self._swap_discount_curve: YieldTermStructureProtocol | None = None

    @abstractmethod
    def _make_legs(self) -> tuple[Leg, Leg]:
        """The base leg and the other leg."""

    def _discount_curve(self) -> YieldTermStructureProtocol | None:
        """The curve for both legs. There is none before the helper is given the curve being bootstrapped."""
        given = linked(self._discount_handle)
        return self._term_structure if self._term_structure is None or given is None else given

    def _observe_all(self, indices: Iterable[IborIndex]) -> None:
        for index in indices:
            observe(self, index)
        observe(self, self._discount_handle)

    def _schedule(self, tenor: Period) -> Schedule:
        assert self._earliest_date is not None
        return (
            MakeSchedule()
            .from_date(self._earliest_date)
            # unadjusted, to avoid a spurious stub
            .to(self._earliest_date + self._tenor)
            .with_tenor(tenor)
            .with_calendar(self._calendar)
            .with_convention(self._convention)
            .with_end_of_month(self._end_of_month)
            .with_rule(self._rule)
            .build()
        )

    def _ibor_leg(self, index: IborIndex, use_indexed_coupons: bool | None, stubs: StubIndexSelection) -> Leg:
        """One coupon per fixing: the leg pays at the tenor of its index."""
        return (
            IborLeg(self._schedule(index.tenor()), index)
            .with_notionals(100.0)
            .with_payment_lag(self._payment_lag)
            .with_indexed_coupons(use_indexed_coupons)
            .with_stub_index_selection(stubs)
            .build()
        )

    def _overnight_leg(
        self, tenor: Period, index: OvernightIndex, averaging_method: RateAveraging, telescopic_value_dates: bool
    ) -> Leg:
        return (
            OvernightLeg(self._schedule(tenor), index)
            .with_notionals(100.0)
            .with_payment_lag(self._payment_lag)
            .with_telescopic_value_dates(telescopic_value_dates and averaging_method == RateAveraging.Compound)
            .with_averaging_method(averaging_method)
            .build()
        )

    def _unobserved_curves(self) -> tuple[YieldTermStructureProtocol | None, ...]:
        """The curves that do not notify the swap."""
        return (self._term_structure,)

    def _make_swap(self) -> Swap:
        swap = Swap.from_legs(*self._make_legs())
        self._swap_discount_curve = self._discount_curve()
        swap.set_pricing_engine(DiscountingSwapEngine(self._swap_discount_curve))
        return swap

    def _initialize_dates(self) -> None:
        self._earliest_date = self._calendar.advance(
            self._today(), self._settlement_days, TimeUnit.Days, BusinessDayConvention.Following
        )
        with unobserved(*self._unobserved_curves()):
            self._swap = self._make_swap()
        last_coupons = [leg[-1] for leg in self._swap.legs()]
        self._maturity_date = max(_accrual_end(c) for c in last_coupons)
        self._latest_relevant_date = max(
            self._maturity_date, *(c.date() for c in last_coupons), *(_last_fixing_end(c) for c in last_coupons)
        )
        self._apply_pillar_choice(PillarChoice.LastRelevantDate)

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        relinked = ts is not self._term_structure
        super().set_term_structure(ts)
        if relinked or self._discount_curve() is not self._swap_discount_curve:
            with unobserved(*self._unobserved_curves()):
                self._swap = self._make_swap()

    def implied_quote(self) -> float:
        # The curve may have changed without a notification.
        self._swap.deep_update()
        return -divide(self._swap.npv(), self._swap.leg_bps(self._basis_leg)) * BASIS_POINT

    def swap(self) -> Swap:
        """The underlying basis swap."""
        return self._swap


@final
class IborIborBasisSwapRateHelper(_BasisSwapRateHelper):
    """Rate helper for bootstrapping over ibor-ibor basis swaps.

    ``payment_lag`` applies to both legs. The irregular coupons of a leg can fix on other indices, see
    :class:`~pquantlib.cashflows.stub_ibor_coupon.StubIndexSelection`; not those of the leg whose curve is
    bootstrapped, because the candidates keep their own forecast curves.

    # C++ parity: ``IborIborBasisSwapRateHelper`` (basisswapratehelpers.hpp:37-96, .cpp:30-152).
    """

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        base_index: IborIndex | None,
        other_index: IborIndex | None,
        discount_handle: YieldTermStructureProtocol | None,
        bootstrap_base_curve: bool,
        use_indexed_coupons: bool | None = None,
        rule: DateGeneration = DateGeneration.Backward,
        payment_lag: int = 0,
        base_stub_index_selection: StubIndexSelection | None = None,
        other_stub_index_selection: StubIndexSelection | None = None,
    ) -> None:
        base_stubs = base_stub_index_selection or StubIndexSelection()
        other_stubs = other_stub_index_selection or StubIndexSelection()
        qassert.require(base_index is not None, "null base ibor index")
        qassert.require(other_index is not None, "null other ibor index")
        assert base_index is not None
        assert other_index is not None
        _require_no_stubs(base_stubs if bootstrap_base_curve else other_stubs)
        super().__init__(
            basis, tenor, settlement_days, calendar, convention, end_of_month, discount_handle, bootstrap_base_curve,
            payment_lag, rule,
        )
        self._use_indexed_coupons: bool | None = use_indexed_coupons
        self._base_stubs: StubIndexSelection = base_stubs
        self._other_stubs: StubIndexSelection = other_stubs

        # The index whose curve is bootstrapped must not bring one of its own.
        self._base_index: IborIndex = base_index.clone(None) if bootstrap_base_curve else base_index
        self._other_index: IborIndex = other_index if bootstrap_base_curve else other_index.clone(None)
        self._observe_all(
            (self._base_index, self._other_index, *self._base_stubs.indices(), *self._other_stubs.indices())
        )
        self._initialize_dates_at_construction()

    def _discount_curve(self) -> YieldTermStructureProtocol | None:
        return self._discount_handle

    def _make_legs(self) -> tuple[Leg, Leg]:
        base_index, other_index = self._base_index, self._other_index
        if self._bootstrap_base_curve:
            base_index = base_index.clone(self._term_structure)
        else:
            other_index = other_index.clone(self._term_structure)
        return (
            self._ibor_leg(base_index, self._use_indexed_coupons, self._base_stubs),
            self._ibor_leg(other_index, self._use_indexed_coupons, self._other_stubs),
        )

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(IborIborBasisSwapRateHelper, self, visitor):
            super().accept(visitor)


@final
class OvernightIborBasisSwapRateHelper(_BasisSwapRateHelper):
    """Rate helper for bootstrapping over overnight-ibor basis swaps.

    By default it bootstraps the forecast curve of the ibor index.

    ``payment_lag`` applies to both legs. The overnight leg pays with ``overnight_payment_frequency``, or else at the
    tenor of the ibor index; ``NoFrequency`` gives one coupon over the whole swap. Telescopic value dates are only
    used for compounded coupons. ``basis_on_ibor_leg`` solves for a margin on the ibor leg instead of the overnight
    one. ``ibor_stub_index_selection`` is only allowed when the overnight curve is bootstrapped, because the
    candidates keep their own forecast curves.

    # C++ parity: ``OvernightIborBasisSwapRateHelper`` (basisswapratehelpers.hpp:99-183, .cpp:156-302).
    """

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        base_index: OvernightIndex | None,
        other_index: IborIndex | None,
        discount_handle: YieldTermStructureProtocol | None = None,
        bootstrap_base_curve: bool = False,
        payment_lag: int = 0,
        overnight_payment_frequency: Frequency | None = None,
        use_indexed_coupons: bool | None = None,
        rule: DateGeneration = DateGeneration.Backward,
        averaging_method: RateAveraging = RateAveraging.Compound,
        telescopic_value_dates: bool = False,
        basis_on_ibor_leg: bool = False,
        ibor_stub_index_selection: StubIndexSelection | None = None,
    ) -> None:
        ibor_stubs = ibor_stub_index_selection or StubIndexSelection()
        qassert.require(base_index is not None, "null base overnight index")
        qassert.require(other_index is not None, "null other ibor index")
        assert base_index is not None
        assert other_index is not None
        if not bootstrap_base_curve:
            _require_no_stubs(ibor_stubs)
        super().__init__(
            basis, tenor, settlement_days, calendar, convention, end_of_month, discount_handle, bootstrap_base_curve,
            payment_lag, rule,
        )
        self._overnight_payment_frequency: Frequency | None = overnight_payment_frequency
        self._use_indexed_coupons: bool | None = use_indexed_coupons
        self._averaging_method: RateAveraging = averaging_method
        self._telescopic_value_dates: bool = telescopic_value_dates
        self._basis_leg = 1 if basis_on_ibor_leg else 0
        self._ibor_stubs: StubIndexSelection = ibor_stubs

        # The index whose curve is bootstrapped must not bring one of its own.
        self._base_index: OvernightIndex = base_index.clone(None) if bootstrap_base_curve else base_index
        self._other_index: IborIndex = other_index if bootstrap_base_curve else other_index.clone(None)
        self._observe_all((self._base_index, self._other_index, *self._ibor_stubs.indices()))
        self._initialize_dates_at_construction()

    def _make_legs(self) -> tuple[Leg, Leg]:
        base_index, other_index = self._base_index, self._other_index
        if self._bootstrap_base_curve:
            base_index = base_index.clone(self._term_structure)
        else:
            other_index = other_index.clone(self._term_structure)
        frequency = self._overnight_payment_frequency
        tenor = other_index.tenor() if frequency is None else Period.from_frequency(frequency)
        return (
            self._overnight_leg(tenor, base_index, self._averaging_method, self._telescopic_value_dates),
            self._ibor_leg(other_index, self._use_indexed_coupons, self._ibor_stubs),
        )

    def _unobserved_curves(self) -> tuple[YieldTermStructureProtocol | None, ...]:
        """# C++ parity: ``setTermStructure`` (basisswapratehelpers.cpp:274-288) links the discount curve unobserved."""
        return self._term_structure, self._discount_handle

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(OvernightIborBasisSwapRateHelper, self, visitor):
            super().accept(visitor)


@final
class OvernightOvernightBasisSwapRateHelper(_BasisSwapRateHelper):
    """Rate helper for bootstrapping over overnight-overnight basis swaps.

    Both legs have the same schedule and payment lag, and each has its own averaging method. Telescopic value dates
    are only used for compounded legs. ``NoFrequency`` gives one coupon on each leg over the whole swap.

    # C++ parity: ``OvernightOvernightBasisSwapRateHelper`` (basisswapratehelpers.hpp:186-252, .cpp:306-433).
    """

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        settlement_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        base_index: OvernightIndex | None,
        other_index: OvernightIndex | None,
        discount_handle: YieldTermStructureProtocol | None = None,
        bootstrap_base_curve: bool = False,
        payment_lag: int = 0,
        payment_frequency: Frequency = Frequency.Annual,
        base_averaging_method: RateAveraging = RateAveraging.Compound,
        other_averaging_method: RateAveraging = RateAveraging.Compound,
        telescopic_value_dates: bool = False,
        rule: DateGeneration = DateGeneration.Backward,
    ) -> None:
        qassert.require(base_index is not None, "null base overnight index")
        qassert.require(other_index is not None, "null other overnight index")
        assert base_index is not None
        assert other_index is not None
        super().__init__(
            basis, tenor, settlement_days, calendar, convention, end_of_month, discount_handle, bootstrap_base_curve,
            payment_lag, rule,
        )
        self._payment_frequency: Frequency = payment_frequency
        self._base_averaging_method: RateAveraging = base_averaging_method
        self._other_averaging_method: RateAveraging = other_averaging_method
        self._telescopic_value_dates: bool = telescopic_value_dates

        # The index whose curve is bootstrapped must not bring one of its own.
        self._base_index: OvernightIndex = base_index.clone(None) if bootstrap_base_curve else base_index
        self._other_index: OvernightIndex = other_index if bootstrap_base_curve else other_index.clone(None)
        self._observe_all((self._base_index, self._other_index))
        self._initialize_dates_at_construction()

    def _make_legs(self) -> tuple[Leg, Leg]:
        base_index, other_index = self._base_index, self._other_index
        if self._bootstrap_base_curve:
            base_index = base_index.clone(self._term_structure)
        else:
            other_index = other_index.clone(self._term_structure)
        tenor = Period.from_frequency(self._payment_frequency)
        telescopic = self._telescopic_value_dates
        return (
            self._overnight_leg(tenor, base_index, self._base_averaging_method, telescopic),
            self._overnight_leg(tenor, other_index, self._other_averaging_method, telescopic),
        )

    def _unobserved_curves(self) -> tuple[YieldTermStructureProtocol | None, ...]:
        """# C++ parity: ``setTermStructure`` (basisswapratehelpers.cpp:406-420) links the discount curve unobserved."""
        return self._term_structure, self._discount_handle

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(OvernightOvernightBasisSwapRateHelper, self, visitor):
            super().accept(visitor)


__all__ = [
    "IborIborBasisSwapRateHelper",
    "OvernightIborBasisSwapRateHelper",
    "OvernightOvernightBasisSwapRateHelper",
]
