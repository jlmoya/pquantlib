"""Cross-currency basis-swap rate helpers.

# C++ parity: ql/experimental/termstructures/crosscurrencyratehelpers.{hpp,cpp}
# (v1.44.1).

Helpers for bootstrapping a discount curve from quoted cross-currency
(xccy) swaps. Following the C++ conventions for a pair like EUR-USD:
EUR is the *base* currency, USD the *quote* currency; the base/quote
legs and the basis/collateral/notional flags are defined relative to
those roles (see N. Moreni & A. Pallavicini, 2015, "FX Modelling in
Collateralized Markets").

Hierarchy:

* :class:`CrossCurrencySwapRateHelperBase` — shared date setup +
  notional-exchange dates.
* :class:`CrossCurrencyBasisSwapRateHelperBase` — two-floating-leg base.
* :class:`ConstNotionalCrossCurrencyBasisSwapRateHelper` — constant
  notionals on both legs.
* :class:`MtMCrossCurrencyBasisSwapRateHelper` — one leg's notional
  resets to the prevailing FX each period (marked-to-market).
* :class:`ConstNotionalCrossCurrencySwapRateHelper` — fixed-vs-floating
  par xccy swap (the FX spot cancels at par).

The payment lag applies to the coupons. The notionals are exchanged on the
effective and maturity dates, unless a constant-notional basis swap is told to
lag them as well.

Each helper exposes its ``swap()``: unit notionals, zero spreads and a spot FX of
1, so that its fair spread or rate is the implied quote. The helper of the
constant-notional basis swap solves for the basis from the NPV and BPS of each
leg instead (the NPV includes the notional exchanges at both ends).

C++ links a handle to the curve being bootstrapped; here the swap gets another
engine when the helper gets another curve.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, final

from pquantlib import qassert
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
from pquantlib.currencies.currency import Currency
from pquantlib.experimental.fx.discounting_mtm_cross_currency_basis_swap_engine import (
    DiscountingMtMCrossCurrencyBasisSwapEngine,
)
from pquantlib.experimental.fx.mtm_cross_currency_basis_swap import MtMCrossCurrencyBasisSwap
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.const_notional_cross_currency_basis_swap import ConstNotionalCrossCurrencyBasisSwap
from pquantlib.instruments.const_notional_cross_currency_fixed_vs_floating_swap import (
    ConstNotionalCrossCurrencyFixedVsFloatingSwap,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observer import observe, unobserved
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import (
    PillarChoice,
    RelativeDateBootstrapHelper,
)
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.time.date import Date

_SAMPLE_FIXED_RATE = 0.01
_BASIS_POINT = 1.0e-4


def _normalized(frequency: Frequency | None) -> Frequency | None:
    """``NoFrequency`` stands for an unset frequency as well."""
    return None if frequency == Frequency.NoFrequency else frequency


def _leg_schedule(
    evaluation_date: Date,
    tenor: Period,
    frequency: Period,
    fixing_days: int,
    calendar: Calendar,
    convention: BusinessDayConvention,
    end_of_month: bool,
) -> Schedule:
    # C++ parity: crosscurrencyratehelpers.cpp (legSchedule).
    qassert.require(
        tenor >= frequency,
        "XCCY instrument tenor should not be smaller than coupon frequency.",
    )
    reference_date = calendar.adjust(evaluation_date, BusinessDayConvention.Following)
    earliest = calendar.advance(
        reference_date, fixing_days, TimeUnit.Days, convention
    )
    maturity = earliest + tenor
    return (
        MakeSchedule()
        .from_date(earliest)
        .to(maturity)
        .with_tenor(frequency)
        .with_calendar(calendar)
        .with_convention(convention)
        .with_end_of_month(end_of_month)
        .backwards()
        .build()
    )


def _floating_leg_schedule(
    evaluation_date: Date,
    tenor: Period,
    fixing_days: int,
    calendar: Calendar,
    convention: BusinessDayConvention,
    end_of_month: bool,
    idx: IborIndex,
    payment_frequency: Frequency | None,
) -> Schedule:
    # C++ parity: crosscurrencyratehelpers.cpp (floatingLegSchedule).
    if payment_frequency is None:
        qassert.require(
            not isinstance(idx, OvernightIndex), "Require payment frequency for overnight indices."
        )
        freq_period = idx.tenor()
    else:
        freq_period = Period.from_frequency(payment_frequency)
    return _leg_schedule(
        evaluation_date, tenor, freq_period, fixing_days, calendar, convention, end_of_month
    )


def _build_floating_leg(
    schedule: Schedule,
    idx: IborIndex,
    payment_lag: int,
    use_indexed_coupons: bool | None,
    stub_index_selection: StubIndexSelection,
) -> list[CashFlow]:
    # C++ parity: crosscurrencyratehelpers.cpp (buildFloatingLeg).
    if isinstance(idx, OvernightIndex):
        return OvernightLeg(schedule, idx).with_notionals(1.0).with_payment_lag(payment_lag).build()
    return (
        IborLeg(schedule, idx)
        .with_notionals(1.0)
        .with_payment_lag(payment_lag)
        .with_indexed_coupons(use_indexed_coupons)
        .with_stub_index_selection(stub_index_selection)
        .build()
    )


def _npvbps_const_notional_leg(
    leg: list[CashFlow],
    initial_exchange_date: Date,
    final_exchange_date: Date,
    discount_handle: YieldTermStructureProtocol,
) -> tuple[float, float]:
    # C++ parity: crosscurrencyratehelpers.cpp (npvbpsConstNotionalLeg).
    ref = discount_handle.reference_date()
    npv, bps = CashFlows.npvbps(leg, discount_handle, True, ref, ref)
    # Include the notional exchange at start and maturity.
    npv += -1.0 * discount_handle.discount(initial_exchange_date)
    npv += discount_handle.discount(final_exchange_date)
    bps /= _BASIS_POINT
    return npv, bps


class CrossCurrencySwapRateHelperBase(
    RelativeDateBootstrapHelper["YieldTermStructureProtocol"]
):
    """Shared base for cross-currency swap rate helpers.

    # C++ parity: ``class CrossCurrencySwapRateHelperBase :
    # public RelativeDateRateHelper`` in crosscurrencyratehelpers.hpp.
    """

    def __init__(
        self,
        quote: Quote | float,
        tenor: Period,
        fixing_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        collateral_curve: YieldTermStructureProtocol | None,
        payment_lag: int,
        payment_lag_on_notional_exchanges: bool = False,
    ) -> None:
        super().__init__(quote)
        self._tenor: Period = tenor
        self._fixing_days: int = fixing_days
        self._calendar: Calendar = calendar
        self._convention: BusinessDayConvention = convention
        self._end_of_month: bool = end_of_month
        self._payment_lag: int = payment_lag
        self._payment_lag_on_notional_exchanges: bool = payment_lag_on_notional_exchanges
        self._collateral_handle: YieldTermStructureProtocol | None = collateral_curve
        self._initial_notional_exchange_date: Date
        self._final_notional_exchange_date: Date
        observe(self, collateral_curve)

    @abstractmethod
    def _set_engine(self) -> None:
        """Give the swap an engine on the curves that the helper has now."""

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        relinked = ts is not self._term_structure
        super().set_term_structure(ts)
        if relinked:
            with unobserved(ts):
                self._set_engine()

    def _curves(
        self, collateral_first: bool
    ) -> tuple[YieldTermStructureProtocol | None, YieldTermStructureProtocol | None]:
        """The discount curves of the first (base or fixed) and of the second leg."""
        curve, collateral = self._term_structure, self._collateral_handle
        return (collateral, curve) if collateral_first else (curve, collateral)

    def _require_curves(self) -> None:
        qassert.require(self._term_structure is not None, "term structure not set")
        qassert.require(linked(self._collateral_handle) is not None, "collateral term structure not set")

    def _initialize_dates_from_legs(
        self, first_leg: list[CashFlow], second_leg: list[CashFlow]
    ) -> None:
        # C++ parity: crosscurrencyratehelpers.cpp.
        self._earliest_date = min(
            CashFlows.start_date(first_leg), CashFlows.start_date(second_leg)
        )
        self._maturity_date = max(
            CashFlows.maturity_date(first_leg), CashFlows.maturity_date(second_leg)
        )
        # Without a lag this is an adjustment.
        lag = self._payment_lag if self._payment_lag_on_notional_exchanges else 0
        self._initial_notional_exchange_date = self._calendar.advance(
            self._earliest_date, lag, TimeUnit.Days, self._convention
        )
        self._final_notional_exchange_date = self._calendar.advance(
            self._maturity_date, lag, TimeUnit.Days, self._convention
        )
        last_payment_date = max(first_leg[-1].date(), second_leg[-1].date())
        self._latest_relevant_date = max(self._maturity_date, last_payment_date)
        self._apply_pillar_choice(PillarChoice.LastRelevantDate)


class CrossCurrencyBasisSwapRateHelperBase(CrossCurrencySwapRateHelperBase):
    """Base for cross-currency *basis* swap rate helpers (two floating legs).

    # C++ parity: ``class CrossCurrencyBasisSwapRateHelperBase :
    # public CrossCurrencySwapRateHelperBase`` in
    # crosscurrencyratehelpers.hpp.

    An unset payment frequency means the tenor of the index; the quote-currency
    leg first falls back on ``payment_frequency``, which is for the
    base-currency leg. ``payment_lag`` applies to the coupons of both legs.

    ``use_indexed_coupons`` overrides the global setting for Ibor coupons on both
    legs. The irregular coupons of an Ibor leg can fix on other indices, see
    :class:`~pquantlib.cashflows.stub_ibor_coupon.StubIndexSelection`; these must
    bring their own forecast curves.
    """

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        fixing_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        base_currency_index: IborIndex,
        quote_currency_index: IborIndex,
        collateral_curve: YieldTermStructureProtocol | None,
        is_fx_base_currency_collateral_currency: bool,
        is_basis_on_fx_base_currency_leg: bool,
        payment_frequency: Frequency | None = None,
        payment_lag: int = 0,
        quote_currency_payment_frequency: Frequency | None = None,
        use_indexed_coupons: bool | None = None,
        payment_lag_on_notional_exchanges: bool = False,
        base_stub_index_selection: StubIndexSelection | None = None,
        quote_stub_index_selection: StubIndexSelection | None = None,
    ) -> None:
        super().__init__(
            basis, tenor, fixing_days, calendar, convention, end_of_month,
            collateral_curve, payment_lag, payment_lag_on_notional_exchanges,
        )
        self._base_ccy_idx: IborIndex = base_currency_index
        self._quote_ccy_idx: IborIndex = quote_currency_index
        self._is_fx_base_ccy_collateral_ccy: bool = is_fx_base_currency_collateral_currency
        self._is_basis_on_fx_base_ccy_leg: bool = is_basis_on_fx_base_currency_leg
        self._payment_frequency: Frequency | None = _normalized(payment_frequency)
        self._quote_ccy_payment_frequency: Frequency | None = _normalized(quote_currency_payment_frequency)
        self._use_indexed_coupons: bool | None = use_indexed_coupons
        self._base_stubs: StubIndexSelection = base_stub_index_selection or StubIndexSelection()
        self._quote_stubs: StubIndexSelection = quote_stub_index_selection or StubIndexSelection()
        self._base_ccy_schedule: Schedule
        self._quote_ccy_schedule: Schedule
        self._base_ccy_ibor_leg: list[CashFlow] = []
        self._quote_ccy_ibor_leg: list[CashFlow] = []
        for index in (
            base_currency_index, quote_currency_index, *self._base_stubs.indices(), *self._quote_stubs.indices()
        ):
            observe(self, index)
        self._initialize_dates_at_construction()

    def _schedule(self, index: IborIndex, frequency: Frequency | None) -> Schedule:
        return _floating_leg_schedule(
            self._today(), self._tenor, self._fixing_days, self._calendar, self._convention,
            self._end_of_month, index, frequency,
        )

    def _initialize_dates(self) -> None:
        self._base_ccy_schedule = self._schedule(self._base_ccy_idx, self._payment_frequency)
        self._base_ccy_ibor_leg = _build_floating_leg(
            self._base_ccy_schedule, self._base_ccy_idx, self._payment_lag, self._use_indexed_coupons,
            self._base_stubs,
        )
        quote_frequency = self._quote_ccy_payment_frequency
        if quote_frequency is None:
            quote_frequency = self._payment_frequency
        self._quote_ccy_schedule = self._schedule(self._quote_ccy_idx, quote_frequency)
        self._quote_ccy_ibor_leg = _build_floating_leg(
            self._quote_ccy_schedule, self._quote_ccy_idx, self._payment_lag, self._use_indexed_coupons,
            self._quote_stubs,
        )
        self._initialize_dates_from_legs(self._base_ccy_ibor_leg, self._quote_ccy_ibor_leg)
        self._build_swap()
        with unobserved(self._term_structure):
            self._set_engine()

    @abstractmethod
    def _build_swap(self) -> None:
        """The swap pays the base-currency leg; unit notionals, zero spreads."""


@final
class ConstNotionalCrossCurrencyBasisSwapRateHelper(CrossCurrencyBasisSwapRateHelperBase):
    """Constant-notional cross-currency basis swap rate helper.

    With ``payment_lag_on_notional_exchanges`` both exchanges are lagged like the
    coupons: the final one settles together with the final coupon.

    # C++ parity: ``class ConstNotionalCrossCurrencyBasisSwapRateHelper``
    # in crosscurrencyratehelpers.hpp.
    """

    _swap: ConstNotionalCrossCurrencyBasisSwap

    def _build_swap(self) -> None:
        base, quote = self._base_ccy_idx, self._quote_ccy_idx
        self._swap = ConstNotionalCrossCurrencyBasisSwap(
            1.0, base.currency(), self._base_ccy_schedule, base, 0.0, 1.0,
            1.0, quote.currency(), self._quote_ccy_schedule, quote, 0.0, 1.0,
            self._payment_lag, self._payment_lag,
            use_indexed_coupons=self._use_indexed_coupons,
            payment_lag_on_notional_exchanges=self._payment_lag_on_notional_exchanges,
            pay_stub_index_selection=self._base_stubs,
            rec_stub_index_selection=self._quote_stubs,
        )

    def _set_engine(self) -> None:
        base_curve, quote_curve = self._curves(self._is_fx_base_ccy_collateral_ccy)
        self._swap.set_pricing_engine(
            DiscountingConstNotionalCrossCurrencySwapEngine(
                self._quote_ccy_idx.currency(), quote_curve, self._base_ccy_idx.currency(), base_curve,
                SimpleQuote(1.0), True,
            )
        )

    def _npvbps(
        self, leg: list[CashFlow], discount_curve: YieldTermStructureProtocol | None
    ) -> tuple[float, float]:
        assert discount_curve is not None
        return _npvbps_const_notional_leg(
            leg, self._initial_notional_exchange_date, self._final_notional_exchange_date, discount_curve
        )

    def implied_quote(self) -> float:
        self._require_curves()
        base_curve, quote_curve = self._curves(self._is_fx_base_ccy_collateral_ccy)
        base_npv, base_bps = self._npvbps(self._base_ccy_ibor_leg, base_curve)
        quote_npv, quote_bps = self._npvbps(self._quote_ccy_ibor_leg, quote_curve)
        bps = -base_bps if self._is_basis_on_fx_base_ccy_leg else quote_bps
        qassert.require(abs(bps) > 0.0, "null BPS")
        return -(quote_npv - base_npv) / bps

    def swap(self) -> ConstNotionalCrossCurrencyBasisSwap:
        """The underlying par swap."""
        return self._swap

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(ConstNotionalCrossCurrencyBasisSwapRateHelper, self, visitor):
            super().accept(visitor)


@final
class MtMCrossCurrencyBasisSwapRateHelper(CrossCurrencyBasisSwapRateHelperBase):
    """Mark-to-market (resetting-notional) xccy basis swap rate helper.

    The FX rate of each reset is fixed ``fx_reset_fixing_days`` business days
    before the period starts, on ``fx_reset_fixing_calendar`` or else on
    ``calendar``.

    # C++ parity: ``class MtMCrossCurrencyBasisSwapRateHelper`` in
    # crosscurrencyratehelpers.hpp.
    """

    _swap: MtMCrossCurrencyBasisSwap

    def __init__(
        self,
        basis: Quote | float,
        tenor: Period,
        fixing_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        base_currency_index: IborIndex,
        quote_currency_index: IborIndex,
        collateral_curve: YieldTermStructureProtocol | None,
        is_fx_base_currency_collateral_currency: bool,
        is_basis_on_fx_base_currency_leg: bool,
        is_fx_base_currency_leg_resettable: bool,
        payment_frequency: Frequency | None = None,
        payment_lag: int = 0,
        quote_currency_payment_frequency: Frequency | None = None,
        fx_reset_fixing_days: int = 0,
        fx_reset_fixing_calendar: Calendar | None = None,
        use_indexed_coupons: bool | None = None,
        base_stub_index_selection: StubIndexSelection | None = None,
        quote_stub_index_selection: StubIndexSelection | None = None,
    ) -> None:
        self._is_fx_base_ccy_leg_resettable: bool = is_fx_base_currency_leg_resettable
        self._fx_reset_fixing_days: int = fx_reset_fixing_days
        self._fx_reset_fixing_calendar: Calendar = (
            EmptyCalendar() if fx_reset_fixing_calendar is None else fx_reset_fixing_calendar
        )
        super().__init__(
            basis, tenor, fixing_days, calendar, convention, end_of_month,
            base_currency_index, quote_currency_index, collateral_curve,
            is_fx_base_currency_collateral_currency, is_basis_on_fx_base_currency_leg,
            payment_frequency, payment_lag, quote_currency_payment_frequency,
            use_indexed_coupons, False, base_stub_index_selection, quote_stub_index_selection,
        )

    def _build_swap(self) -> None:
        base, quote = self._base_ccy_idx, self._quote_ccy_idx
        self._swap = MtMCrossCurrencyBasisSwap(
            MtMCrossCurrencyBasisSwap.Type.PayFxBaseCurrency,
            1.0, base.currency(), self._base_ccy_schedule, base, 0.0, 1.0,
            1.0, quote.currency(), self._quote_ccy_schedule, quote, 0.0, 1.0,
            self._is_fx_base_ccy_leg_resettable,
            self._fx_reset_fixing_days, self._fx_reset_fixing_calendar,
            self._payment_lag, self._payment_lag,
            self._convention, self._convention,
            use_indexed_coupons=self._use_indexed_coupons,
            fx_base_stub_index_selection=self._base_stubs,
            fx_quote_stub_index_selection=self._quote_stubs,
        )

    def _set_engine(self) -> None:
        base_curve, quote_curve = self._curves(self._is_fx_base_ccy_collateral_ccy)
        self._swap.set_pricing_engine(
            DiscountingMtMCrossCurrencyBasisSwapEngine(
                self._quote_ccy_idx.currency(), quote_curve, self._base_ccy_idx.currency(), base_curve,
                SimpleQuote(1.0), True,
            )
        )

    def implied_quote(self) -> float:
        self._require_curves()
        # The curve may have changed without a notification.
        self._swap.deep_update()
        if self._is_basis_on_fx_base_ccy_leg:
            return self._swap.fair_fx_base_spread()
        return self._swap.fair_fx_quote_spread()

    def swap(self) -> MtMCrossCurrencyBasisSwap:
        """The underlying par swap."""
        return self._swap

    def fx_reset_fixing_days(self) -> int:
        """The business days from an FX fixing date to its value date."""
        return self._fx_reset_fixing_days

    def fx_reset_fixing_calendar(self) -> Calendar:
        """The calendar given for the FX fixing dates, possibly an empty one."""
        return self._fx_reset_fixing_calendar

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(MtMCrossCurrencyBasisSwapRateHelper, self, visitor):
            super().accept(visitor)


@final
class ConstNotionalCrossCurrencySwapRateHelper(CrossCurrencySwapRateHelperBase):
    """Fixed-vs-floating par cross-currency swap rate helper.

    Both legs roll and pay on ``calendar`` with ``convention``; the index has a
    say in the fixings only. Without ``float_payment_frequency`` the floating leg
    pays at the tenor of its index, which an overnight index does not have.

    # C++ parity: ``class ConstNotionalCrossCurrencySwapRateHelper`` in
    # crosscurrencyratehelpers.hpp.
    """

    def __init__(
        self,
        fixed_rate: Quote | float,
        tenor: Period,
        fixing_days: int,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        fixed_frequency: Frequency,
        fixed_day_count: DayCounter,
        float_index: IborIndex | None,
        collateral_curve: YieldTermStructureProtocol | None,
        collateral_on_fixed_leg: bool,
        payment_lag: int = 0,
        use_indexed_coupons: bool | None = None,
        float_payment_frequency: Frequency | None = None,
        float_stub_index_selection: StubIndexSelection | None = None,
    ) -> None:
        qassert.require(float_index is not None, "floating index required")
        assert float_index is not None
        super().__init__(
            fixed_rate, tenor, fixing_days, calendar, convention, end_of_month,
            collateral_curve, payment_lag,
        )
        self._fixed_frequency: Frequency = fixed_frequency
        self._fixed_day_count: DayCounter = fixed_day_count
        self._float_index: IborIndex = float_index
        self._collateral_on_fixed_leg: bool = collateral_on_fixed_leg
        self._use_indexed_coupons: bool | None = use_indexed_coupons
        self._float_payment_frequency: Frequency | None = _normalized(float_payment_frequency)
        self._float_stubs: StubIndexSelection = float_stub_index_selection or StubIndexSelection()
        self._swap: ConstNotionalCrossCurrencyFixedVsFloatingSwap
        for index in (float_index, *self._float_stubs.indices()):
            observe(self, index)
        self._initialize_dates_at_construction()

    def _initialize_dates(self) -> None:
        index, today = self._float_index, self._today()
        fixed_schedule = _leg_schedule(
            today, self._tenor, Period.from_frequency(self._fixed_frequency), self._fixing_days,
            self._calendar, self._convention, self._end_of_month,
        )
        float_schedule = _floating_leg_schedule(
            today, self._tenor, self._fixing_days, self._calendar, self._convention, self._end_of_month,
            index, self._float_payment_frequency,
        )
        self._swap = ConstNotionalCrossCurrencyFixedVsFloatingSwap(
            SwapType.Payer,
            1.0, Currency(), fixed_schedule, _SAMPLE_FIXED_RATE, self._fixed_day_count,
            self._convention, self._payment_lag, self._calendar,
            1.0, index.currency(), float_schedule, index, 0.0,
            self._convention, self._payment_lag, self._calendar,
            use_indexed_coupons=self._use_indexed_coupons,
            float_stub_index_selection=self._float_stubs,
        )
        with unobserved(self._term_structure):
            self._set_engine()
        self._initialize_dates_from_legs(self._swap.leg(0), self._swap.leg(1))

    def _set_engine(self) -> None:
        fixed_curve, float_curve = self._curves(self._collateral_on_fixed_leg)
        self._swap.set_pricing_engine(
            DiscountingConstNotionalCrossCurrencySwapEngine(
                self._float_index.currency(), float_curve, Currency(), fixed_curve, SimpleQuote(1.0), True
            )
        )

    def implied_quote(self) -> float:
        self._require_curves()
        # The curve may have changed without a notification.
        self._swap.deep_update()
        return self._swap.fair_rate()

    def swap(self) -> ConstNotionalCrossCurrencyFixedVsFloatingSwap:
        """The underlying par swap."""
        return self._swap

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(ConstNotionalCrossCurrencySwapRateHelper, self, visitor):
            super().accept(visitor)


__all__ = [
    "ConstNotionalCrossCurrencyBasisSwapRateHelper",
    "ConstNotionalCrossCurrencySwapRateHelper",
    "CrossCurrencyBasisSwapRateHelperBase",
    "CrossCurrencySwapRateHelperBase",
    "MtMCrossCurrencyBasisSwapRateHelper",
]
