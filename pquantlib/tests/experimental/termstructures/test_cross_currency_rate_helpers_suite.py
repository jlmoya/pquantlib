"""The C++ tests of the cross-currency rate helpers.

# C++ parity: test-suite/crosscurrencyratehelpers.cpp, and testRepricesToParOffHelperBootstrappedCurve of
# test-suite/mtmcrosscurrencybasisswap.cpp (v1.44.1), with their inputs and tolerances.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.coupon_pricer import IborCouponPricer
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.cashflows.stub_ibor_coupon import StubIborCoupon, StubIndexSelection
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.currencies.exchange_rate import ExchangeRate
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.fx.discounting_mtm_cross_currency_basis_swap_engine import (
    DiscountingMtMCrossCurrencyBasisSwapEngine,
)
from pquantlib.experimental.fx.fx_reset_cash_flows import FxResetCoupon
from pquantlib.experimental.fx.mtm_cross_currency_basis_swap import MtMCrossCurrencyBasisSwap
from pquantlib.experimental.termstructures.cross_currency_rate_helpers import (
    ConstNotionalCrossCurrencyBasisSwapRateHelper,
    ConstNotionalCrossCurrencySwapRateHelper,
    CrossCurrencySwapRateHelperBase,
    MtMCrossCurrencyBasisSwapRateHelper,
)
from pquantlib.indexes.ibor.bkbm import Bkbm2M, Bkbm3M
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.swap import Leg, Swap
from pquantlib.interest_rate import Compounding
from pquantlib.math.interpolations.log_interpolation import LogLinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.new_zealand import NewZealand
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

_FOLLOWING, _MODIFIED = BusinessDayConvention.Following, BusinessDayConvention.ModifiedFollowing
_ANNUAL, _SEMIANNUAL, _QUARTERLY = Frequency.Annual, Frequency.Semiannual, Frequency.Quarterly
_365 = Actual365Fixed()
_BP = 1.0e-4


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _set_today(day: int, month: Month, year: int) -> Date:
    today = Date.from_ymd(day, month, year)
    ObservableSettings().evaluation_date = today
    return today


def _flat(date: Date, rate: float, day_counter: DayCounter = _365) -> FlatForward:
    return FlatForward.from_rate(date, rate, day_counter)


def _bootstrap(
    date: Date, helpers: Sequence[CrossCurrencySwapRateHelperBase]
) -> PiecewiseYieldCurve:
    curve = PiecewiseYieldCurve(Discount, date, list(helpers), _365, interpolator=LogLinearInterpolation)
    curve.enable_extrapolation()
    return curve


def _first_ibor_coupon(leg: Leg) -> IborCoupon | None:
    for cf in leg:
        coupon = cf.underlying() if isinstance(cf, FxResetCoupon) else cf
        if isinstance(coupon, IborCoupon):
            return coupon
    return None


class _Vars:
    """``CommonVars`` (crosscurrencyratehelpers.cpp:106-322)."""

    def __init__(self) -> None:
        self.settlement_days = 2
        self.convention = _FOLLOWING
        self.calendar = TARGET()
        self.fx_spot = 1.25
        # Moreni and Pallavicini (2015), section 4.2.1, table 2
        self.basis_data = [
            (_years(1), -14.5), (_months(18), -18.5), (_years(2), -20.5), (_years(3), -23.75), (_years(4), -25.5),
            (_years(5), -26.5), (_years(7), -26.75), (_years(10), -26.25), (_years(15), -24.75), (_years(20), -23.25),
            (_years(30), -20.50),
        ]  # fmt: skip
        self.today = self.calendar.adjust(Date.from_ymd(6, Month.September, 2013), _FOLLOWING)
        ObservableSettings().evaluation_date = self.today
        self.instrument_settlement = self.calendar.advance(self.today, self.settlement_days, TimeUnit.Days)
        self.curve_settlement = self.calendar.advance(self.today, 0, TimeUnit.Days)
        self.base_curve, self.quote_curve = _flat(self.curve_settlement, 0.007), _flat(self.curve_settlement, 0.015)
        self.base_index = Euribor(_months(3), self.base_curve)
        self.quote_index = USDLibor(_months(3), self.quote_curve)
        self.base_overnight, self.quote_overnight = Eonia(self.base_curve), Sofr(self.quote_curve)

    def collateral(self, in_base: bool) -> FlatForward:
        return self.base_curve if in_base else self.quote_curve

    def constant(
        self, data: Sequence[tuple[Period, float]], collateral: YieldTermStructureProtocol | None,
        collateral_in_base: bool, basis_on_base: bool,
    ) -> list[ConstNotionalCrossCurrencyBasisSwapRateHelper]:  # fmt: skip
        return [
            ConstNotionalCrossCurrencyBasisSwapRateHelper(
                SimpleQuote(basis * _BP), tenor, self.settlement_days, self.calendar, self.convention, False,
                self.base_index, self.quote_index, collateral, collateral_in_base, basis_on_base,
            )
            for tenor, basis in data
        ]  # fmt: skip

    def resetting(
        self, collateral_in_base: bool, basis_on_base: bool, base_resettable: bool,
        frequency: Frequency | None = None, payment_lag: int = 0, overnight: bool = False,
        quote_frequency: Frequency | None = None,
    ) -> list[MtMCrossCurrencyBasisSwapRateHelper]:  # fmt: skip
        return [
            MtMCrossCurrencyBasisSwapRateHelper(
                SimpleQuote(basis * _BP), tenor, self.settlement_days, self.calendar, self.convention, False,
                self.base_overnight if overnight else self.base_index,
                self.quote_overnight if overnight else self.quote_index,
                self.collateral(collateral_in_base), collateral_in_base, basis_on_base, base_resettable, frequency,
                payment_lag, quote_frequency,
            )
            for tenor, basis in self.basis_data
        ]  # fmt: skip

    def swap(self, tenor: Period, index: IborIndex, notional: float, spread: float, payer: bool) -> Swap:
        """One leg of the basis swap, with its notional exchanges."""
        schedule = _backward_schedule(self.instrument_settlement, tenor, index, self.calendar, self.convention)
        leg = IborLeg(schedule, index).with_notionals(notional).with_spreads(spread).build()
        start, maturity = CashFlows.start_date(leg), CashFlows.maturity_date(leg)
        leg += [SimpleCashFlow(-notional, start), SimpleCashFlow(notional, maturity)]
        return Swap.from_multi([leg], [payer])


def _backward_schedule(
    start: Date, tenor: Period, index: IborIndex, calendar: Calendar, convention: BusinessDayConvention
) -> Schedule:
    return (
        MakeSchedule()
        .from_date(start)
        .to(start + tenor)
        .with_tenor(index.tenor())
        .with_calendar(calendar)
        .with_convention(convention)
        .with_end_of_month(False)
        .backwards()
        .build()
    )


def _check_coupon_modes(use_indexed_coupons: bool | None, expected: bool) -> None:
    v = _Vars()
    terms = (
        SimpleQuote(-20.0 * _BP), _years(2), v.settlement_days, v.calendar, v.convention, False, v.base_index,
        v.quote_index, v.quote_curve, False, True,
    )  # fmt: skip
    helpers = [
        ConstNotionalCrossCurrencyBasisSwapRateHelper(*terms, _SEMIANNUAL, 0, _SEMIANNUAL, use_indexed_coupons),
        MtMCrossCurrencyBasisSwapRateHelper(
            *terms, False, _SEMIANNUAL, 0, _SEMIANNUAL, 0, None, use_indexed_coupons
        ),
        ConstNotionalCrossCurrencySwapRateHelper(
            SimpleQuote(0.01), _years(2), v.settlement_days, v.calendar, v.convention, False, _ANNUAL,
            Thirty360(Convention.BondBasis), v.quote_index, v.quote_curve, False, 0, use_indexed_coupons,
        ),
    ]  # fmt: skip
    for helper in helpers:
        coupons = [c for c in map(_first_ibor_coupon, helper.swap().legs()) if c is not None]
        assert coupons
        for coupon in coupons:
            pricer = coupon.pricer()
            assert isinstance(pricer, IborCouponPricer)
            assert pricer.uses_indexed_coupons() is expected


def test_indexed_coupon_overrides() -> None:
    settings = IborCoupon.Settings()
    settings.create_at_par_coupons()
    _check_coupon_modes(True, True)
    settings.create_indexed_coupons()
    _check_coupon_modes(False, False)
    settings.create_at_par_coupons()
    _check_coupon_modes(None, False)
    settings.create_indexed_coupons()
    _check_coupon_modes(None, True)


def _check_constant_notional_npv(collateral_in_base: bool, basis_on_base: bool) -> None:
    v = _Vars()
    collateral = v.collateral(collateral_in_base)
    curve = _bootstrap(v.curve_settlement, v.constant(v.basis_data, collateral, collateral_in_base, basis_on_base))
    collateral_engine, foreign_engine = DiscountingSwapEngine(collateral), DiscountingSwapEngine(curve)
    for tenor, quote in v.basis_data:
        basis = quote * _BP
        base = v.swap(tenor, v.base_index, 1.0, basis if basis_on_base else 0.0, False)
        other = v.swap(tenor, v.quote_index, v.fx_spot, 0.0 if basis_on_base else basis, True)
        base.set_pricing_engine(collateral_engine if collateral_in_base else foreign_engine)
        other.set_pricing_engine(foreign_engine if collateral_in_base else collateral_engine)
        assert abs(v.fx_spot * base.npv() + other.npv()) <= 1.0e-12, tenor


def test_const_notional_basis_swaps_with_collateral_in_quote_and_basis_in_base_ccy() -> None:
    _check_constant_notional_npv(False, True)


def test_const_notional_basis_swaps_with_collateral_in_base_and_basis_in_quote_ccy() -> None:
    _check_constant_notional_npv(True, False)


def test_const_notional_basis_swaps_with_collateral_and_basis_in_base_ccy() -> None:
    _check_constant_notional_npv(True, True)


def test_const_notional_basis_swaps_with_collateral_and_basis_in_quote_ccy() -> None:
    _check_constant_notional_npv(False, False)


def _zeros(date: Date, helpers: Sequence[CrossCurrencySwapRateHelperBase], maturities: list[Date]) -> list[float]:
    curve = _bootstrap(date, helpers)
    return [
        curve.zero_rate(d, Compounding.Continuous, _ANNUAL, False, _365).rate() for d in maturities
    ]


def _check_same_zeros(
    v: _Vars,
    first: Sequence[CrossCurrencySwapRateHelperBase],
    second: Sequence[CrossCurrencySwapRateHelperBase],
    tolerance: float,
) -> None:
    maturities = [h.maturity_date() for h in first]
    zeros = (_zeros(v.curve_settlement, helpers, maturities) for helpers in (first, second))
    for d, x, y in zip(maturities, *zeros, strict=True):
        assert __import__('tolspy3').under((x), (y), (tolerance), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:274'), d


def _check_resetting(
    collateral_in_base: bool, basis_on_base: bool, base_resettable: bool, frequency: Frequency | None = None,
    payment_lag: int = 0, overnight: bool = False, quote_frequency: Frequency | None = None,
) -> None:  # fmt: skip
    """Resetting and constant notionals give curves that differ by a few basis points only."""
    v = _Vars()
    resetting = v.resetting(
        collateral_in_base, basis_on_base, base_resettable, frequency, payment_lag, overnight, quote_frequency
    )
    constant = v.constant(v.basis_data, v.collateral(collateral_in_base), collateral_in_base, basis_on_base)
    _check_same_zeros(v, resetting, constant, 1.0e-4 * 5)


def test_resetting_basis_swaps_with_collateral_in_quote_and_basis_in_base_ccy() -> None:
    _check_resetting(False, True, False)


def test_resetting_basis_swaps_with_collateral_in_base_and_basis_in_quote_ccy() -> None:
    _check_resetting(True, False, True)


def test_resetting_basis_swaps_with_collateral_and_basis_in_base_ccy() -> None:
    _check_resetting(True, True, True)


def test_resetting_basis_swaps_with_collateral_and_basis_in_quote_ccy() -> None:
    _check_resetting(False, False, False)


def test_resetting_basis_swaps_with_arbitrary_freq() -> None:
    _check_resetting(False, True, False, Frequency.Weekly)


def test_resetting_basis_swaps_with_asymmetric_frequencies() -> None:
    _check_resetting(False, True, False, _SEMIANNUAL, 0, False, _QUARTERLY)


def test_resetting_basis_swaps_treat_no_frequency_as_unset() -> None:
    v, none = _Vars(), Frequency.NoFrequency
    first = v.resetting(False, True, False)
    second = v.resetting(False, True, False, none, quote_frequency=none)
    _check_same_zeros(v, first, second, 1.0e-12)


def test_resetting_basis_swaps_quote_frequency_defaults_to_base() -> None:
    v = _Vars()
    first = v.resetting(False, True, False, _SEMIANNUAL)
    second = v.resetting(False, True, False, _SEMIANNUAL, quote_frequency=_SEMIANNUAL)
    _check_same_zeros(v, first, second, 1.0e-12)


def test_resetting_basis_swaps_with_payment_lag() -> None:
    _check_resetting(False, True, False, None, 2)


def test_mtm_helper_matches_standalone_with_asymmetric_fx_holidays() -> None:
    today = _set_today(3, Month.July, 2024)
    leg_calendar = TARGET()
    fx_calendar = JointCalendar([TARGET(), UnitedStates(UnitedStates.Market.Settlement)])
    start = leg_calendar.advance(today, 3, TimeUnit.Days)
    fx_fixing_date = fx_calendar.advance(start, -2, TimeUnit.Days)
    assert start == Date.from_ymd(8, Month.July, 2024)
    assert fx_fixing_date == today
    # July 4th is a business day of TARGET and a holiday in the US: the FX calendar decides
    assert leg_calendar.advance(start, -2, TimeUnit.Days) == Date.from_ymd(4, Month.July, 2024)

    eur, usd = EURCurrency(), USDCurrency()
    eur_forecast, usd_curve = _flat(today, 0.015), _flat(today, 0.030)
    eur_index, usd_index = Euribor(_months(3), eur_forecast), USDLibor(_months(3), usd_curve)
    ExchangeRateManager().add(ExchangeRate(eur, usd, 1.25), fx_fixing_date, fx_fixing_date)

    basis = 10.0e-4
    helper = MtMCrossCurrencyBasisSwapRateHelper(
        SimpleQuote(basis), _years(1), 3, leg_calendar, _FOLLOWING, False, eur_index, usd_index, usd_curve, False,
        False, False, _QUARTERLY, 2, _SEMIANNUAL, 2, fx_calendar,
    )  # fmt: skip
    eur_discount = _bootstrap(today, [helper])
    eur_discount.discount(helper.maturity_date())
    helper_swap = helper.swap()

    def standalone(fixing_days: int, calendar: Calendar | None) -> MtMCrossCurrencyBasisSwap:
        swap = MtMCrossCurrencyBasisSwap(
            MtMCrossCurrencyBasisSwap.Type.PayFxBaseCurrency,
            1.0, eur, helper_swap.fx_base_schedule(), eur_index, 0.0, 1.0,
            1.0, usd, helper_swap.fx_quote_schedule(), usd_index, 0.0, 1.0,
            False, fixing_days, calendar, 2, 2, _FOLLOWING, _FOLLOWING,
        )  # fmt: skip
        swap.set_pricing_engine(
            DiscountingMtMCrossCurrencyBasisSwapEngine(usd, usd_curve, eur, eur_discount, SimpleQuote(1.0), True)
        )
        return swap

    lagged = standalone(2, fx_calendar)
    coupons: list[FxResetCoupon] = []
    for x, y in zip(helper_swap.resetting_leg(), lagged.resetting_leg(), strict=True):
        assert x.date() == y.date()
        assert isinstance(x, FxResetCoupon) == isinstance(y, FxResetCoupon)
        if isinstance(x, FxResetCoupon) and isinstance(y, FxResetCoupon):
            coupons.append(x)
            assert x.fx_reset_date() == y.fx_reset_date()
            assert x.fx_reset_value_date() == y.fx_reset_value_date()
    assert coupons[0].fx_reset_date() == fx_fixing_date
    assert coupons[0].fx_reset_value_date() == start
    assert __import__('tolspy3').under((helper_swap.npv()), (lagged.npv()), (1.0e-12), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:380')
    assert __import__('tolspy3').under((helper_swap.fair_fx_quote_spread()), (lagged.fair_fx_quote_spread()), (1.0e-12), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:381')
    assert __import__('tolspy3').under((helper_swap.fair_fx_quote_spread()), (basis), (1.0e-10), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:382')

    # without the two days the first reset is in the future, so today's fixing is not used
    zero_lag = standalone(0, None)
    first = next(cf for cf in zero_lag.resetting_leg() if isinstance(cf, FxResetCoupon))
    assert first.fx_reset_date() == start
    assert abs(zero_lag.fair_fx_quote_spread() - lagged.fair_fx_quote_spread()) > 1.0e-8


def test_resetting_basis_swaps_with_overnight_index() -> None:
    _check_resetting(False, True, False, _QUARTERLY, 0, True)


def test_resetting_basis_swaps_with_overnight_index_exception() -> None:
    with pytest.raises(LibraryException):
        _check_resetting(False, True, False, None, 0, True)


def test_exception_when_instrument_tenor_shorter_than_index_frequency() -> None:
    v = _Vars()
    with pytest.raises(LibraryException):
        v.constant([(_months(1), 10.0)], None, True, True)


def test_const_notional_cross_currency_swap_rate_helper_relinking() -> None:
    """C++ relinks the collateral handle; the port has none, so here the quote behind the curve changes."""
    today = _set_today(15, Month.January, 2026)
    rate = SimpleQuote(0.02)
    collateral = FlatForward(today, rate, _365)
    helper = ConstNotionalCrossCurrencySwapRateHelper(
        SimpleQuote(0.018), _years(5), 2, TARGET(), _FOLLOWING, True, _ANNUAL, Thirty360(Convention.BondBasis),
        Euribor(_months(3), _flat(today, 0.017)), collateral, True,
    )  # fmt: skip
    helper.set_term_structure(_flat(today, 0.02, Actual360()))
    old_quote = helper.implied_quote()
    rate.set_value(0.03)
    assert helper.implied_quote() != old_quote


def test_const_notional_helper_floating_leg_convention() -> None:
    today = _set_today(29, Month.July, 2026)
    calendar = WeekendsOnly()
    curve = _flat(today, 0.04, Actual360())
    index = OvernightIndex("ON", 2, USDCurrency(), calendar, Actual360(), curve)
    assert index.business_day_convention() == _FOLLOWING

    # July 31st, 2027 is a Saturday
    helper = ConstNotionalCrossCurrencySwapRateHelper(
        SimpleQuote(0.0), _years(1), 2, calendar, _MODIFIED, False, _SEMIANNUAL, _365, index, curve, False, 0, None,
        _SEMIANNUAL,
    )  # fmt: skip
    maturity, swap = Date.from_ymd(30, Month.July, 2027), helper.swap()
    assert helper.maturity_date() == maturity
    assert swap.fixed_schedule().end_date == maturity
    assert swap.float_schedule().end_date == maturity
    assert swap.fixed_payment_bdc() == _MODIFIED
    assert swap.float_payment_bdc() == _MODIFIED


def test_const_notional_helper_ignores_index_fixing_calendar() -> None:
    today = _set_today(1, Month.July, 2026)
    calendar, us = WeekendsOnly(), UnitedStates(UnitedStates.Market.GovernmentBond)
    curve = _flat(today, 0.04, Actual360())
    # July 3rd, 2027 is a Saturday, and the 5th a holiday in the US
    maturity = Date.from_ymd(5, Month.July, 2027)
    assert us.is_holiday(maturity)

    helpers = [
        ConstNotionalCrossCurrencySwapRateHelper(
            SimpleQuote(0.0), _years(1), 2, calendar, _MODIFIED, False, _SEMIANNUAL, _365,
            OvernightIndex(name, 2, USDCurrency(), fixing_calendar, Actual360(), curve), curve, False, 0, None,
            _SEMIANNUAL,
        )
        for name, fixing_calendar in (("ON weekend", calendar), ("ON US", us))
    ]  # fmt: skip
    weekend, american = helpers
    assert weekend.swap().float_schedule().end_date == maturity
    assert american.swap().float_schedule().end_date == maturity
    assert american.swap().fixed_schedule().end_date == maturity
    assert american.maturity_date() == weekend.maturity_date()


def test_const_notional_helper_floating_payment_frequency() -> None:
    today = _set_today(15, Month.July, 2026)
    calendar = TARGET()
    curve = _flat(today, 0.04, Actual360())
    overnight = OvernightIndex("ON", 0, EURCurrency(), calendar, Actual360(), curve)
    euribor = Euribor(_months(3), curve)

    def make(index: IborIndex, frequency: Frequency | None) -> ConstNotionalCrossCurrencySwapRateHelper:
        return ConstNotionalCrossCurrencySwapRateHelper(
            SimpleQuote(0.01), _years(1), 2, calendar, _FOLLOWING, False, _ANNUAL, _365, index, curve, False, 0,
            None, frequency,
        )  # fmt: skip

    with pytest.raises(LibraryException):
        make(overnight, None)
    helper = make(overnight, _SEMIANNUAL)
    assert helper.swap().float_schedule().size() == 3
    assert helper.swap().fixed_schedule().size() == 2
    for frequency, size in ((None, 5), (_SEMIANNUAL, 3), (Frequency.NoFrequency, 5)):
        assert make(euribor, frequency).swap().float_schedule().size() == size


def test_payment_lag_does_not_delay_notional_exchanges() -> None:
    today = _set_today(15, Month.July, 2026)
    helper = ConstNotionalCrossCurrencySwapRateHelper(
        SimpleQuote(0.02), _months(3), 2, TARGET(), _FOLLOWING, False, _QUARTERLY, Actual360(),
        Euribor(_months(3), _flat(today, 0.017)), _flat(today, 0.02), False, 2,
    )  # fmt: skip
    effective, maturity = Date.from_ymd(17, Month.July, 2026), Date.from_ymd(19, Month.October, 2026)
    coupon_payment = Date.from_ymd(21, Month.October, 2026)
    for leg in helper.swap().legs():
        assert [cf.date() for cf in leg] == [effective, maturity, coupon_payment]
    assert helper.earliest_date() == effective
    assert helper.maturity_date() == maturity
    assert helper.latest_date() == coupon_payment


def test_basis_helpers_with_payment_lag_match_underlying_swaps() -> None:
    v = _Vars()
    terms = (
        SimpleQuote(-20.0 * _BP), _years(5), v.settlement_days, v.calendar, v.convention, False, v.base_index,
        v.quote_index, v.quote_curve, False, True,
    )  # fmt: skip
    constant = ConstNotionalCrossCurrencyBasisSwapRateHelper(*terms, None, 2)
    constant.set_term_structure(v.base_curve)
    assert __import__('tolspy3').under((constant.implied_quote()), (constant.swap().fair_pay_spread()), (1.0e-12), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:509')

    resetting = MtMCrossCurrencyBasisSwapRateHelper(*terms, False, None, 2)
    resetting.set_term_structure(v.base_curve)
    assert __import__('tolspy3').under((resetting.implied_quote()), (resetting.swap().fair_fx_base_spread()), (1.0e-12), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:513')


def _check_const_notional_helper(collateral_on_fixed_leg: bool, payment_lag: int) -> None:
    today = _set_today(20, Month.March, 2030)
    collateral = _flat(today, 0.02)
    euribor = Euribor(_months(3), _flat(today, 0.017))
    calendar, thirty360 = TARGET(), Thirty360(Convention.BondBasis)
    quotes = [(5, 0.018), (7, 0.019), (10, 0.022), (15, 0.024), (20, 0.028)]
    curve = _bootstrap(
        today,
        [
            ConstNotionalCrossCurrencySwapRateHelper(
                SimpleQuote(q), _years(n), 5, calendar, _FOLLOWING, True, _ANNUAL, thirty360, euribor, collateral,
                collateral_on_fixed_leg, payment_lag,
            )
            for n, q in quotes
        ],
    )  # fmt: skip
    collateral_engine, curve_engine = DiscountingSwapEngine(collateral), DiscountingSwapEngine(curve)

    for n, q in quotes:
        settlement = calendar.advance(today, 5, TimeUnit.Days)
        maturity = calendar.advance_period(settlement, _years(n), _FOLLOWING, True)

        def schedule(tenor: Period, end_of_month: bool, start: Date = settlement, end: Date = maturity) -> Schedule:
            return Schedule.from_rule(
                start, end, tenor, calendar, _FOLLOWING, _FOLLOWING, DateGeneration.Forward, end_of_month
            )

        fixed_leg = (
            FixedRateLeg(schedule(Period.from_frequency(_ANNUAL), True))
            .with_notionals(1.0)
            .with_coupon_rates(q, thirty360)
            .with_payment_lag(payment_lag)
            .with_payment_adjustment(_FOLLOWING)
            .with_payment_calendar(calendar)
            .build()
        )
        float_leg = (
            IborLeg(schedule(euribor.tenor(), False), euribor)
            .with_notionals(1.0)
            .with_spreads(0.0)
            .with_payment_lag(payment_lag)
            .with_payment_adjustment(_FOLLOWING)
            .with_payment_calendar(calendar)
            .build()
        )
        exchanges: list[CashFlow] = [
            SimpleCashFlow(-1.0, CashFlows.start_date(fixed_leg)),
            SimpleCashFlow(1.0, CashFlows.maturity_date(fixed_leg)),
        ]
        fixed = Swap.from_multi([exchanges[:1] + fixed_leg + exchanges[1:]], [True])
        floating = Swap.from_multi([exchanges[:1] + float_leg + exchanges[1:]], [False])
        fixed.set_pricing_engine(collateral_engine if collateral_on_fixed_leg else curve_engine)
        floating.set_pricing_engine(curve_engine if collateral_on_fixed_leg else collateral_engine)
        assert abs(fixed.npv() + floating.npv()) <= 1.0e-10, n


def test_const_notional_helper_collateral_on_fixed_leg() -> None:
    _check_const_notional_helper(True, 0)


def test_const_notional_helper_collateral_on_floating_leg() -> None:
    _check_const_notional_helper(False, 5)


class _NewZealand:
    """The market of the four tests of the stub indices. The 9M swap has a broken first period."""

    def __init__(self) -> None:
        self.today = _set_today(27, Month.May, 2026)
        self.calendar = NewZealand()
        self.usd_curve = _flat(self.today, 0.015, Actual360())
        self.bkbm2, self.bkbm3 = Bkbm2M(_flat(self.today, 0.02)), Bkbm3M(_flat(self.today, 0.04))
        self.sofr = Sofr(self.usd_curve)
        self.stubs = StubIndexSelection(StubIndexSelection.Convention.Interpolated, [self.bkbm2, self.bkbm3])

    def check_stub_coupon(self, leg: Leg) -> None:
        coupon = _first_ibor_coupon(leg)
        assert isinstance(coupon, StubIborCoupon)
        fixing_date, value_date = coupon.fixing_date(), coupon.accrual_start_date()
        target = coupon.accrual_end_date()
        short, long = self.bkbm2.maturity_date(value_date), self.bkbm3.maturity_date(value_date)
        assert short < target < long
        short_rate, long_rate = self.bkbm2.fixing(fixing_date), self.bkbm3.fixing(fixing_date)
        expected = short_rate + (long_rate - short_rate) * (float(target - short) / float(long - short))
        assert __import__('tolspy3').under((coupon.index_fixing()), (expected), (1e-14), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:600')
        assert abs(coupon.index_fixing() - long_rate) > 1e-4

    def check_bootstrap(
        self, helpers: Sequence[CrossCurrencySwapRateHelperBase]
    ) -> PiecewiseYieldCurve:
        curve = _bootstrap(self.today, helpers)
        curve.discount(1.0)
        for helper in helpers:
            assert __import__('tolspy3').under((helper.implied_quote()), (helper.quote().value()), (1e-10), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:609')
        return curve

    def check_base_stub(
        self, make: Callable[[float, Period, StubIndexSelection | None], CrossCurrencySwapRateHelperBase]
    ) -> None:
        """The stub indices move the curve at the broken pillar."""
        data = [(-5e-4, _months(6)), (-7e-4, _months(9)), (-9e-4, _years(1))]
        with_stubs = [make(basis, tenor, self.stubs) for basis, tenor in data]
        curve = self.check_bootstrap(with_stubs)
        plain = _bootstrap(self.today, [make(basis, tenor, None) for basis, tenor in data])
        pillar = with_stubs[1].maturity_date()
        assert abs(curve.discount(pillar) - plain.discount(pillar)) > 1e-6


@pytest.mark.parametrize("base_resettable", [False, True])
def test_resetting_basis_swaps_with_interpolated_stub_index(base_resettable: bool) -> None:
    m = _NewZealand()

    def make(basis: float, tenor: Period, stubs: StubIndexSelection | None) -> MtMCrossCurrencyBasisSwapRateHelper:
        return MtMCrossCurrencyBasisSwapRateHelper(
            SimpleQuote(basis), tenor, 2, m.calendar, _MODIFIED, False, m.bkbm3, m.sofr, m.usd_curve, False, True,
            base_resettable, _QUARTERLY, 0, _QUARTERLY, 0, None, True, stubs,
        )  # fmt: skip

    m.check_stub_coupon(make(-7e-4, _months(9), m.stubs).swap().leg(0))
    m.check_base_stub(make)


def test_const_notional_basis_swaps_with_interpolated_stub_index() -> None:
    m = _NewZealand()

    def make(
        basis: float, tenor: Period, stubs: StubIndexSelection | None
    ) -> ConstNotionalCrossCurrencyBasisSwapRateHelper:
        return ConstNotionalCrossCurrencyBasisSwapRateHelper(
            SimpleQuote(basis), tenor, 2, m.calendar, _MODIFIED, False, m.bkbm3, m.sofr, m.usd_curve, False, True,
            _QUARTERLY, 0, _QUARTERLY, True, False, stubs,
        )  # fmt: skip

    m.check_stub_coupon(make(-7e-4, _months(9), m.stubs).swap().leg(0))
    m.check_base_stub(make)


def test_basis_swaps_with_quote_leg_stub_index() -> None:
    m = _NewZealand()
    data = [(-5e-4, _months(6)), (-7e-4, _months(9)), (-9e-4, _years(1))]
    for base_resettable in (False, True):
        resetting = [
            MtMCrossCurrencyBasisSwapRateHelper(
                SimpleQuote(basis), tenor, 2, m.calendar, _MODIFIED, False, m.sofr, m.bkbm3, m.usd_curve, True,
                True, base_resettable, _QUARTERLY, 0, _QUARTERLY, 0, None, True, None, m.stubs,
            )
            for basis, tenor in data
        ]  # fmt: skip
        m.check_stub_coupon(resetting[1].swap().leg(1))
        m.check_bootstrap(resetting)

    constant = [
        ConstNotionalCrossCurrencyBasisSwapRateHelper(
            SimpleQuote(basis), tenor, 2, m.calendar, _MODIFIED, False, m.sofr, m.bkbm3, m.usd_curve, True, True,
            _QUARTERLY, 0, _QUARTERLY, True, False, None, m.stubs,
        )
        for basis, tenor in data
    ]  # fmt: skip
    m.check_stub_coupon(constant[1].swap().leg(1))
    m.check_bootstrap(constant)


def test_fixed_vs_floating_swaps_with_float_leg_stub_index() -> None:
    m = _NewZealand()
    helpers = [
        ConstNotionalCrossCurrencySwapRateHelper(
            SimpleQuote(rate), tenor, 2, m.calendar, _MODIFIED, False, _QUARTERLY, _365, m.bkbm3, m.usd_curve, True,
            0, True, None, m.stubs,
        )
        for rate, tenor in ((0.030, _months(6)), (0.032, _months(9)), (0.034, _years(1)))
    ]  # fmt: skip
    m.check_stub_coupon(helpers[1].swap().leg(1))
    m.check_bootstrap(helpers)


@pytest.mark.parametrize("base_resettable", [False, True])
@pytest.mark.parametrize("basis_on_base", [False, True])
@pytest.mark.parametrize("collateral_in_base", [False, True])
def test_reprices_to_par_off_helper_bootstrapped_curve(
    collateral_in_base: bool, basis_on_base: bool, base_resettable: bool
) -> None:
    calendar = TARGET()
    today = calendar.adjust(Date.from_ymd(6, Month.September, 2013), _FOLLOWING)
    ObservableSettings().evaluation_date = today
    settlement = calendar.advance(today, 2, TimeUnit.Days)
    eur_forecast, usd_forecast = _flat(today, 0.007), _flat(today, 0.015)
    eur_index, usd_index = Euribor(_months(3), eur_forecast), USDLibor(_months(3), usd_forecast)
    basis_data = [(1, -14.5), (2, -20.5), (5, -26.5), (10, -26.25), (30, -20.50)]
    tolerance = 1.0e-8

    helpers = [
        MtMCrossCurrencyBasisSwapRateHelper(
            SimpleQuote(q * _BP), _years(n), 2, calendar, _FOLLOWING, False, eur_index, usd_index,
            eur_forecast if collateral_in_base else usd_forecast, collateral_in_base, basis_on_base, base_resettable,
            None, 0, None, 2, calendar,
        )
        for n, q in basis_data
    ]  # fmt: skip
    curve = _bootstrap(today, helpers)
    engine = DiscountingMtMCrossCurrencyBasisSwapEngine(
        USDCurrency(), curve if collateral_in_base else usd_forecast,
        EURCurrency(), eur_forecast if collateral_in_base else curve, SimpleQuote(1.0),
    )  # fmt: skip
    for n, q in basis_data:
        basis = q * _BP
        eur_schedule, usd_schedule = (
            _backward_schedule(settlement, _years(n), index, calendar, _FOLLOWING) for index in (eur_index, usd_index)
        )
        swap = MtMCrossCurrencyBasisSwap(
            MtMCrossCurrencyBasisSwap.Type.PayFxBaseCurrency,
            1.0, EURCurrency(), eur_schedule, eur_index, basis if basis_on_base else 0.0, 1.0,
            1.0, USDCurrency(), usd_schedule, usd_index, 0.0 if basis_on_base else basis, 1.0,
            base_resettable, 2, calendar,
        )  # fmt: skip
        swap.set_pricing_engine(engine)
        assert abs(swap.npv()) <= tolerance, n

    for helper, (_, q) in zip(helpers, basis_data, strict=True):
        assert helper.fx_reset_fixing_days() == 2
        assert helper.fx_reset_fixing_calendar() == calendar
        underlying = helper.swap()
        underlying.deep_update()
        coupon = next(cf for cf in underlying.resetting_leg() if isinstance(cf, FxResetCoupon))
        assert coupon.fx_reset_date() == calendar.advance(coupon.fx_reset_value_date(), -2, TimeUnit.Days)
        fair = underlying.fair_fx_base_spread() if basis_on_base else underlying.fair_fx_quote_spread()
        assert __import__('tolspy3').under((fair), (q * _BP), (tolerance), False, 'pquantlib/tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py:741')
