"""Cross-currency basis-swap rate helpers.

# C++ parity: ql/experimental/termstructures/crosscurrencyratehelpers.{hpp,cpp}
# (v1.43).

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

The basis helpers solve for the basis from the NPV and BPS of each leg (the
NPV includes the notional exchanges at both ends); the fixed-vs-floating
helper asks a :class:`ConstNotionalCrossCurrencyFixedVsFloatingSwap`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from pquantlib import qassert
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.currencies.currency import Currency
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.const_notional_cross_currency_fixed_vs_floating_swap import (
    ConstNotionalCrossCurrencyFixedVsFloatingSwap,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observer import observe
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import (
    PillarChoice,
    RelativeDateBootstrapHelper,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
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
    from pquantlib.time.calendar import Calendar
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


def _build_floating_leg(
    evaluation_date: Date,
    tenor: Period,
    fixing_days: int,
    calendar: Calendar,
    convention: BusinessDayConvention,
    end_of_month: bool,
    idx: IborIndex,
    payment_frequency: Frequency | None,
    payment_lag: int,
) -> list[CashFlow]:
    # C++ parity: crosscurrencyratehelpers.cpp (buildFloatingLeg).
    if payment_frequency is None:
        qassert.require(
            not isinstance(idx, OvernightIndex), "Require payment frequency for overnight indices."
        )
        freq_period = idx.tenor()
    else:
        freq_period = Period.from_frequency(payment_frequency)

    schedule = _leg_schedule(
        evaluation_date, tenor, freq_period, fixing_days, calendar, convention, end_of_month
    )
    if isinstance(idx, OvernightIndex):
        return OvernightLeg(schedule, idx).with_notionals(1.0).with_payment_lag(payment_lag).build()
    return IborLeg(schedule, idx).with_notionals(1.0).with_payment_lag(payment_lag).build()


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


def _npvbps_resetting_leg(
    leg: list[CashFlow],
    payment_lag: int,
    payment_calendar: Calendar,
    convention: BusinessDayConvention,
    discount_handle: YieldTermStructureProtocol,
    foreign_handle: YieldTermStructureProtocol,
) -> tuple[float, float]:
    # C++ parity: crosscurrencyratehelpers.cpp (ResettingLegCalculator
    # + npvbpsResettingLeg). The notional on the resetting leg is reset each
    # period to the implied forward FX (ratio of foreign/domestic discounts).
    npv = 0.0
    bps = 0.0
    for cf in leg:
        if not isinstance(cf, Coupon):
            continue
        start = cf.accrual_start_date()
        end = cf.accrual_end_date()
        accrual = cf.accrual_period()
        notional_adj = foreign_handle.discount(start) / discount_handle.discount(start)
        adjusted_notional = cf.nominal() * notional_adj

        if payment_lag == 0:
            discount_start = discount_handle.discount(start)
            discount_end = discount_handle.discount(end)
        else:
            payment_start = payment_calendar.advance(
                start, payment_lag, TimeUnit.Days, convention
            )
            payment_end = payment_calendar.advance(
                end, payment_lag, TimeUnit.Days, convention
            )
            discount_start = discount_handle.discount(payment_start)
            discount_end = discount_handle.discount(payment_end)

        npv_redeemed = adjusted_notional * discount_end * (1.0 + cf.rate() * accrual)
        npv_borrowed = -adjusted_notional * discount_start
        npv += npv_redeemed + npv_borrowed
        bps += adjusted_notional * discount_end * accrual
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
    ) -> None:
        super().__init__(quote)
        self._tenor: Period = tenor
        self._fixing_days: int = fixing_days
        self._calendar: Calendar = calendar
        self._convention: BusinessDayConvention = convention
        self._end_of_month: bool = end_of_month
        self._payment_lag: int = payment_lag
        self._collateral_handle: YieldTermStructureProtocol | None = collateral_curve
        self._initial_notional_exchange_date: Date
        self._final_notional_exchange_date: Date
        observe(self, collateral_curve)

    def _curves(self, collateral_first: bool) -> tuple[YieldTermStructureProtocol, YieldTermStructureProtocol]:
        """The discount curves of the first (base or fixed) and of the second leg."""
        curve, collateral = self._term_structure, self._collateral_handle
        qassert.require(curve is not None, "term structure not set")
        qassert.require(collateral is not None, "collateral term structure not set")
        assert curve is not None
        assert collateral is not None
        return (collateral, curve) if collateral_first else (curve, collateral)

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
        if self._payment_lag == 0:
            self._initial_notional_exchange_date = self._earliest_date
            self._final_notional_exchange_date = self._maturity_date
        else:
            self._initial_notional_exchange_date = self._calendar.advance(
                self._earliest_date, self._payment_lag, TimeUnit.Days, self._convention
            )
            self._final_notional_exchange_date = self._calendar.advance(
                self._maturity_date, self._payment_lag, TimeUnit.Days, self._convention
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
    base-currency leg. ``payment_lag`` applies to both legs.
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
    ) -> None:
        super().__init__(
            basis, tenor, fixing_days, calendar, convention, end_of_month,
            collateral_curve, payment_lag,
        )
        self._base_ccy_idx: IborIndex = base_currency_index
        self._quote_ccy_idx: IborIndex = quote_currency_index
        self._is_fx_base_ccy_collateral_ccy: bool = is_fx_base_currency_collateral_currency
        self._is_basis_on_fx_base_ccy_leg: bool = is_basis_on_fx_base_currency_leg
        self._payment_frequency: Frequency | None = _normalized(payment_frequency)
        self._quote_ccy_payment_frequency: Frequency | None = _normalized(quote_currency_payment_frequency)
        self._base_ccy_ibor_leg: list[CashFlow] = []
        self._quote_ccy_ibor_leg: list[CashFlow] = []
        observe(self, base_currency_index)
        observe(self, quote_currency_index)
        self._initialize_dates_at_construction()

    def _leg(self, index: IborIndex, frequency: Frequency | None) -> list[CashFlow]:
        return _build_floating_leg(
            self._today(), self._tenor, self._fixing_days, self._calendar, self._convention,
            self._end_of_month, index, frequency, self._payment_lag,
        )

    def _initialize_dates(self) -> None:
        self._base_ccy_ibor_leg = self._leg(self._base_ccy_idx, self._payment_frequency)
        quote_frequency = self._quote_ccy_payment_frequency
        if quote_frequency is None:
            quote_frequency = self._payment_frequency
        self._quote_ccy_ibor_leg = self._leg(self._quote_ccy_idx, quote_frequency)
        self._initialize_dates_from_legs(self._base_ccy_ibor_leg, self._quote_ccy_ibor_leg)

    def _npvbps_const(
        self, leg: list[CashFlow], discount_curve: YieldTermStructureProtocol
    ) -> tuple[float, float]:
        return _npvbps_const_notional_leg(
            leg, self._initial_notional_exchange_date, self._final_notional_exchange_date, discount_curve
        )

    def _npvbps_resetting(
        self,
        leg: list[CashFlow],
        discount_curve: YieldTermStructureProtocol,
        foreign_curve: YieldTermStructureProtocol,
    ) -> tuple[float, float]:
        return _npvbps_resetting_leg(
            leg, self._payment_lag, self._calendar, self._convention, discount_curve, foreign_curve
        )

    def _fair_basis(self, base: tuple[float, float], quote: tuple[float, float]) -> float:
        """The basis from the NPV and BPS of the base-currency and quote-currency legs."""
        bps = -base[1] if self._is_basis_on_fx_base_ccy_leg else quote[1]
        qassert.require(abs(bps) > 0.0, "null BPS")
        return -(quote[0] - base[0]) / bps


@final
class ConstNotionalCrossCurrencyBasisSwapRateHelper(CrossCurrencyBasisSwapRateHelperBase):
    """Constant-notional cross-currency basis swap rate helper.

    # C++ parity: ``class ConstNotionalCrossCurrencyBasisSwapRateHelper``
    # in crosscurrencyratehelpers.hpp.
    """

    def implied_quote(self) -> float:
        base_curve, quote_curve = self._curves(self._is_fx_base_ccy_collateral_ccy)
        return self._fair_basis(
            self._npvbps_const(self._base_ccy_ibor_leg, base_curve),
            self._npvbps_const(self._quote_ccy_ibor_leg, quote_curve),
        )


@final
class MtMCrossCurrencyBasisSwapRateHelper(CrossCurrencyBasisSwapRateHelperBase):
    """Mark-to-market (resetting-notional) xccy basis swap rate helper.

    # C++ parity: ``class MtMCrossCurrencyBasisSwapRateHelper`` in
    # crosscurrencyratehelpers.hpp.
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
        is_fx_base_currency_leg_resettable: bool,
        payment_frequency: Frequency | None = None,
        payment_lag: int = 0,
        quote_currency_payment_frequency: Frequency | None = None,
    ) -> None:
        self._is_fx_base_ccy_leg_resettable: bool = is_fx_base_currency_leg_resettable
        super().__init__(
            basis, tenor, fixing_days, calendar, convention, end_of_month,
            base_currency_index, quote_currency_index, collateral_curve,
            is_fx_base_currency_collateral_currency, is_basis_on_fx_base_currency_leg,
            payment_frequency, payment_lag, quote_currency_payment_frequency,
        )

    def implied_quote(self) -> float:
        base_leg, quote_leg = self._base_ccy_ibor_leg, self._quote_ccy_ibor_leg
        base_curve, quote_curve = self._curves(self._is_fx_base_ccy_collateral_ccy)
        if self._is_fx_base_ccy_leg_resettable:
            base = self._npvbps_resetting(base_leg, base_curve, quote_curve)
            quote = self._npvbps_const(quote_leg, quote_curve)
        else:
            base = self._npvbps_const(base_leg, base_curve)
            quote = self._npvbps_resetting(quote_leg, quote_curve, base_curve)
        return self._fair_basis(base, quote)


@final
class ConstNotionalCrossCurrencySwapRateHelper(CrossCurrencySwapRateHelperBase):
    """Fixed-vs-floating par cross-currency swap rate helper.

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
        float_index: IborIndex,
        collateral_curve: YieldTermStructureProtocol | None,
        collateral_on_fixed_leg: bool,
        payment_lag: int = 0,
    ) -> None:
        super().__init__(
            fixed_rate, tenor, fixing_days, calendar, convention, end_of_month,
            collateral_curve, payment_lag,
        )
        self._fixed_frequency: Frequency = fixed_frequency
        self._fixed_day_count: DayCounter = fixed_day_count
        self._float_index: IborIndex = float_index
        self._collateral_on_fixed_leg: bool = collateral_on_fixed_leg
        self._xccy_swap: ConstNotionalCrossCurrencyFixedVsFloatingSwap
        observe(self, float_index)
        self._initialize_dates_at_construction()

    def _initialize_dates(self) -> None:
        index = self._float_index
        float_frequency = _normalized(index.tenor().frequency())
        if float_frequency is None:
            qassert.require(
                not isinstance(index, OvernightIndex), "Require payment frequency for overnight indices."
            )
            float_tenor = index.tenor()
        else:
            float_tenor = Period.from_frequency(float_frequency)

        today, nominal = self._today(), 1.0
        self._xccy_swap = ConstNotionalCrossCurrencyFixedVsFloatingSwap(
            SwapType.Payer,
            nominal,
            Currency(),
            _leg_schedule(
                today, self._tenor, Period.from_frequency(self._fixed_frequency), self._fixing_days,
                self._calendar, self._convention, self._end_of_month,
            ),
            _SAMPLE_FIXED_RATE,
            self._fixed_day_count,
            self._convention,
            self._payment_lag,
            self._calendar,
            nominal,
            index.currency(),
            _leg_schedule(
                today, self._tenor, float_tenor, self._fixing_days, index.fixing_calendar(),
                index.business_day_convention(), self._end_of_month,
            ),
            index,
            0.0,
            index.business_day_convention(),
            self._payment_lag,
            self._calendar,
        )
        self._set_engine()
        self._initialize_dates_from_legs(self._xccy_swap.leg(0), self._xccy_swap.leg(1))

    def _set_engine(self) -> None:
        if self._term_structure is None or self._collateral_handle is None:
            return
        fixed_curve, float_curve = self._curves(self._collateral_on_fixed_leg)
        self._xccy_swap.set_pricing_engine(
            DiscountingConstNotionalCrossCurrencySwapEngine(
                self._float_index.currency(), float_curve, Currency(), fixed_curve, SimpleQuote(1.0), True
            )
        )

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        relinked = ts is not self._term_structure
        super().set_term_structure(ts)
        if relinked:
            self._set_engine()

    def implied_quote(self) -> float:
        self._curves(self._collateral_on_fixed_leg)
        # The curve may have changed without a notification.
        self._xccy_swap.deep_update()
        return self._xccy_swap.fair_rate()


__all__ = [
    "ConstNotionalCrossCurrencyBasisSwapRateHelper",
    "ConstNotionalCrossCurrencySwapRateHelper",
    "CrossCurrencyBasisSwapRateHelperBase",
    "CrossCurrencySwapRateHelperBase",
    "MtMCrossCurrencyBasisSwapRateHelper",
]
