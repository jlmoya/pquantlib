"""The C++ tests of the mark-to-market cross-currency basis swap.

# C++ parity: test-suite/mtmcrosscurrencybasisswap.cpp (v1.44.1), with its inputs and tolerances.

``testRepricesToParOffHelperBootstrappedCurve`` is in
``tests/experimental/termstructures/test_cross_currency_rate_helpers_suite.py``, with those of the rate helpers.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.asia import JPYCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency, GBPCurrency
from pquantlib.currencies.exchange_rate import ExchangeRate
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.fx.discounting_mtm_cross_currency_basis_swap_engine import (
    DiscountingMtMCrossCurrencyBasisSwapEngine,
)
from pquantlib.experimental.fx.fx_reset_cash_flows import (
    DiscountingFxResetPricer,
    FxReset,
    FxResetConvention,
    FxResetCoupon,
    FxResetNotionalExchange,
    set_fx_reset_pricer,
)
from pquantlib.experimental.fx.mtm_cross_currency_basis_swap import MtMCrossCurrencyBasisSwap
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.jpy_libor import JPYLibor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.const_notional_cross_currency_basis_swap import ConstNotionalCrossCurrencyBasisSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_FOLLOWING, _MODIFIED = BusinessDayConvention.Following, BusinessDayConvention.ModifiedFollowing
_PRECEDING, _UNADJUSTED = BusinessDayConvention.Preceding, BusinessDayConvention.Unadjusted
_FORWARD, _BACKWARD = DateGeneration.Forward, DateGeneration.Backward
_CALENDAR = TARGET()
_EUR, _USD = EURCurrency(), USDCurrency()
_PAY_BASE = MtMCrossCurrencyBasisSwap.Type.PayFxBaseCurrency
_3M = Period(3, TimeUnit.Months)
_SEPTEMBER = Date.from_ymd(11, Month.September, 2018)


def _close(actual: float, expected: float, percent: float) -> None:
    """``QL_CHECK_CLOSE``: the difference relative to both, in percent."""
    difference = abs(actual - expected)
    assert difference <= percent / 100.0 * min(abs(actual), abs(expected)), (actual, expected)


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _quarterly(
    start: Date, end: Date, convention: BusinessDayConvention, rule: DateGeneration, calendar: Calendar = _CALENDAR
) -> Schedule:
    return Schedule.from_rule(start, end, _3M, calendar, convention, convention, rule, False)


def _flat(ref: Date, r: float) -> FlatForward:
    return FlatForward.from_rate(ref, r, Actual360())


class _Market:
    """USD is the domestic (NPV) currency, EUR the foreign one."""

    def __init__(self, today: Date, usd: float, eur: float) -> None:
        ObservableSettings().evaluation_date = today
        self.usd_curve, self.eur_curve = _flat(today, usd), _flat(today, eur)
        self.usd_index, self.eur_index = USDLibor(_3M, self.usd_curve), Euribor(_3M, self.eur_curve)

    def engine(self, spot: float | SimpleQuote, *dates: Date | None) -> DiscountingMtMCrossCurrencyBasisSwapEngine:
        quote = spot if isinstance(spot, SimpleQuote) else SimpleQuote(spot)
        return DiscountingMtMCrossCurrencyBasisSwapEngine(
            _USD, self.usd_curve, _EUR, self.eur_curve, quote, None, *dates
        )


def _reset_coupons(leg: list[CashFlow]) -> list[FxResetCoupon]:
    return [cf for cf in leg if isinstance(cf, FxResetCoupon)]


def _reset_exchanges(leg: list[CashFlow]) -> list[FxResetNotionalExchange]:
    return [cf for cf in leg if isinstance(cf, FxResetNotionalExchange)]


def test_fair_fx_quote_spread_reprices_to_zero() -> None:
    market = _Market(_SEPTEMBER, 0.02, 0.01)
    start = _CALENDAR.advance(_SEPTEMBER, 2, TimeUnit.Days)
    schedule = _quarterly(start, start + _years(5), _MODIFIED, _BACKWARD)
    usd_nominal, spot_fx = 10000000.0, 1.10
    engine = market.engine(spot_fx)

    def make_swap(eur_spread: float) -> MtMCrossCurrencyBasisSwap:
        swap = MtMCrossCurrencyBasisSwap(
            _PAY_BASE, usd_nominal, _USD, schedule, market.usd_index, 0.0, 1.0,
            usd_nominal / spot_fx, _EUR, schedule, market.eur_index, eur_spread, 1.0, False,
        )  # fmt: skip
        swap.set_pricing_engine(engine)
        return swap

    swap = make_swap(0.0)
    assert swap.resetting_leg_index() == 1
    assert abs(make_swap(swap.fair_fx_quote_spread()).npv()) <= 1.0e-2


def test_fx_reset_observation_dates_and_projection() -> None:
    today = Date.from_ymd(1, Month.July, 2024)
    market = _Market(today, 0.05, 0.01)
    start = Date.from_ymd(8, Month.July, 2024)
    schedule = _quarterly(start, start + _months(6), _FOLLOWING, _FORWARD)
    fx_calendar = JointCalendar([TARGET(), UnitedStates(UnitedStates.Market.Settlement)])
    convention = FxResetConvention(2, fx_calendar)
    eur_nominal, spot_fx = 10000000.0, 1.10
    spot = SimpleQuote(spot_fx)
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, eur_nominal, _EUR, schedule, market.eur_index, 0.0, 1.0,
        eur_nominal * spot_fx, _USD, schedule, market.usd_index, 0.0, 1.0, False,
        convention.fixing_days(), convention.fixing_calendar(),
    )  # fmt: skip
    assert not swap.fx_reset_fixing_calendar().empty()
    swap.set_pricing_engine(market.engine(spot))
    automatically_dated_npv = swap.npv()

    first_coupon = _reset_coupons(swap.resetting_leg())[0]
    first_exchange = _reset_exchanges(swap.resetting_leg())[0]
    assert first_coupon.fx_reset_date() == Date.from_ymd(3, Month.July, 2024)
    assert first_coupon.fx_reset_value_date() == start
    settle_date = convention.value_date(today)
    assert settle_date == Date.from_ymd(3, Month.July, 2024)
    assert convention.value_date(first_coupon.fx_reset_date()) == start
    assert first_exchange.previous_reset() is None
    current = first_exchange.current_reset()
    assert current is not None
    assert current.fixing_date == first_coupon.fx_reset_date()
    assert current.value_date == first_coupon.fx_reset_value_date()
    assert first_coupon.fx_reset_pricer() is None
    assert first_exchange.fx_reset_pricer() is None

    usd_curve, eur_curve = market.usd_curve, market.eur_curve
    pricer = DiscountingFxResetPricer(_EUR, _USD, eur_curve, usd_curve, spot, True, settle_date)
    expected_forward = (
        spot_fx
        * usd_curve.discount(settle_date)
        / eur_curve.discount(settle_date)
        * eur_curve.discount(start)
        / usd_curve.discount(start)
    )
    rates, notionals = swap.fx_reset_rates(), swap.fx_reset_notionals()
    coupons = _reset_coupons(swap.resetting_leg())
    assert len(rates) == len(notionals) == len(coupons)
    for coupon, rate, notional in zip(coupons, rates, notionals, strict=True):
        expected = pricer.fx_rate(coupon.fx_reset())
        _close(rate, expected, 1.0e-10)
        _close(notional, eur_nominal * expected, 1.0e-10)
    _close(rates[0], expected_forward, 1.0e-10)

    spot.set_value(1.20)
    _close(swap.fx_reset_rates()[0], rates[0] * 1.20 / spot_fx, 1.0e-10)
    _close(swap.fx_reset_notionals()[0], notionals[0] * 1.20 / spot_fx, 1.0e-10)
    spot.set_value(spot_fx)

    set_fx_reset_pricer(swap.resetting_leg(), pricer)
    _close(first_coupon.nominal(), eur_nominal * expected_forward, 1.0e-10)

    # the date that the engine derives from the convention of the swap, given explicitly
    swap.set_pricing_engine(market.engine(spot_fx, None, None, settle_date))
    assert __import__('tolspy3').under((swap.npv()), (automatically_dated_npv), (1.0e-10 * eur_nominal), False, 'pquantlib/tests/experimental/fx/test_mtm_cross_currency_basis_swap_suite.py:203')

    # the same rate at the reference date, which overrides the convention
    reference_date_fx = spot_fx * usd_curve.discount(settle_date) / eur_curve.discount(settle_date)
    swap.set_pricing_engine(market.engine(reference_date_fx, None, None, today))
    assert __import__('tolspy3').under((swap.npv()), (automatically_dated_npv), (1.0e-10 * eur_nominal), False, 'pquantlib/tests/experimental/fx/test_mtm_cross_currency_basis_swap_suite.py:208')


def test_reset_fixing_state_uses_evaluation_date() -> None:
    today = Date.from_ymd(1, Month.July, 2024)
    ObservableSettings().evaluation_date = today
    spot_date = _CALENDAR.advance(today, 2, TimeUnit.Days)
    pricer = DiscountingFxResetPricer(
        _EUR, _USD, _flat(spot_date, 0.01), _flat(spot_date, 0.05), SimpleQuote(1.10), True, spot_date
    )
    reset = FxReset(today, spot_date)

    # today's fixing is before the reference date of the curves; without a published one it is forecast
    _close(pricer.fx_rate(reset), 1.10, 1.0e-12)
    ExchangeRateManager().add(ExchangeRate(_EUR, _USD, 1.25), today, today)
    _close(pricer.fx_rate(reset), 1.25, 1.0e-12)

    ExchangeRateManager().clear()
    ObservableSettings().enforces_todays_historic_fixings = True
    with pytest.raises(LibraryException):
        pricer.fx_rate(reset)


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


def test_fx_reset_coupon_updates() -> None:
    """C++ relinks the forecast handle; the port has none, so here the quote behind the curve changes."""
    today = Date.from_ymd(1, Month.July, 2024)
    ObservableSettings().evaluation_date = today
    forecast_rate = SimpleQuote(0.01)
    forecast_curve = FlatForward(today, forecast_rate, Actual360())
    index = Euribor(_3M, forecast_curve)
    start = _CALENDAR.advance(today, 2, TimeUnit.Days)
    schedule = _quarterly(start, start + _3M, _FOLLOWING, _FORWARD)
    underlying = IborLeg(schedule, index).with_notionals(1.0).build()[0]
    assert isinstance(underlying, FloatingRateCoupon)

    coupon = FxResetCoupon(underlying, 1000000.0, FxReset(start, start))
    spot = SimpleQuote(1.10)
    pricer = DiscountingFxResetPricer(_USD, _EUR, forecast_curve, forecast_curve, spot, False)
    coupon.set_fx_reset_pricer(pricer)
    coupon.forward_first_notification_only()

    # changes of the pricer and of the underlying coupon are both forwarded after a calculation
    coupon.amount()
    flag = _Flag()
    coupon.register_with(flag)
    spot.set_value(1.11)
    assert flag.up

    flag.up = False
    coupon.amount()
    forecast_rate.set_value(0.02)
    assert flag.up

    coupon.rate()
    underlying.rate()
    assert coupon.is_calculated()
    assert underlying.is_calculated()
    coupon.deep_update()
    assert not coupon.is_calculated()
    assert not underlying.is_calculated()


def test_known_fx_reset_before_accrual_start() -> None:
    today = Date.from_ymd(5, Month.July, 2024)
    market = _Market(today, 0.05, 0.01)
    start = Date.from_ymd(8, Month.July, 2024)
    schedule = _quarterly(start, start + _months(6), _FOLLOWING, _FORWARD)
    fx_calendar = JointCalendar([TARGET(), UnitedStates(UnitedStates.Market.Settlement)])
    convention = FxResetConvention(2, fx_calendar)
    fx_fixing_date, fixed_fx = Date.from_ymd(3, Month.July, 2024), 1.25
    ExchangeRateManager().add(ExchangeRate(_EUR, _USD, fixed_fx), fx_fixing_date, fx_fixing_date)
    for index, fixing in ((market.eur_index, 0.01), (market.usd_index, 0.05)):
        fixing_date = index.fixing_date(start)
        if fixing_date < today:
            index.add_fixing(fixing_date, fixing)

    eur_nominal = 10000000.0
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, eur_nominal, _EUR, schedule, market.eur_index, 0.0, 1.0,
        eur_nominal * 1.10, _USD, schedule, market.usd_index, 0.0, 1.0, False,
        convention.fixing_days(), convention.fixing_calendar(),
    )  # fmt: skip
    swap.set_pricing_engine(market.engine(1.10))
    swap.npv()

    first_coupon = _reset_coupons(swap.resetting_leg())[0]
    assert first_coupon.fx_reset_date() == fx_fixing_date
    assert first_coupon.fx_reset_value_date() == start
    set_fx_reset_pricer(
        swap.resetting_leg(),
        DiscountingFxResetPricer(_EUR, _USD, market.eur_curve, market.usd_curve, SimpleQuote(1.10), True),
    )
    _close(first_coupon.nominal(), eur_nominal * fixed_fx, 1.0e-10)


def test_resettable_leg_cash_flows_match_leg_results() -> None:
    market = _Market(_SEPTEMBER, 0.02, 0.01)
    start = _CALENDAR.advance(_SEPTEMBER, 2, TimeUnit.Days)
    schedule = _quarterly(start, start + _years(5), _MODIFIED, _BACKWARD)
    usd_nominal, spot_fx = 10000000.0, 1.10
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, usd_nominal, _USD, schedule, market.usd_index, 0.0, 1.0,
        usd_nominal / spot_fx, _EUR, schedule, market.eur_index, 10.0e-4, 1.0, False,
    )  # fmt: skip
    assert swap.fx_reset_fixing_calendar().empty()
    swap.set_pricing_engine(market.engine(spot_fx))

    resetting = swap.resetting_leg_index()
    leg_npv = swap.in_ccy_leg_npv(resetting)
    assert leg_npv is not None
    usd_curve, eur_curve = market.usd_curve, market.eur_curve
    set_fx_reset_pricer(
        swap.leg(resetting),
        DiscountingFxResetPricer(_USD, _EUR, usd_curve, eur_curve, SimpleQuote(spot_fx), False),
    )

    leg = swap.leg(resetting)
    coupons, exchanges = _reset_coupons(leg), _reset_exchanges(leg)
    assert len(coupons) + len(exchanges) == len(leg)
    assert len(exchanges) == len(coupons) + 1
    for coupon in coupons:
        reset = coupon.fx_reset_date()
        expected = usd_nominal * (1.0 / spot_fx) * usd_curve.discount(reset) / eur_curve.discount(reset)
        _close(coupon.nominal(), expected, 1.0e-8)
    npv = sum(cf.amount() * eur_curve.discount(cf.date()) for cf in leg)
    assert __import__('tolspy3').under((npv), (leg_npv), (1.0e-8 * usd_nominal), False, 'pquantlib/tests/experimental/fx/test_mtm_cross_currency_basis_swap_suite.py:341')


def _add_fixings(swap: MtMCrossCurrencyBasisSwap, condition: Callable[[Date], bool], *fixings: float) -> None:
    for leg_no, fixing in enumerate(fixings):
        for cf in swap.leg(leg_no):
            if isinstance(cf, FloatingRateCoupon) and condition(cf.fixing_date()):
                index = cf.index()
                assert isinstance(index, IborIndex)
                index.add_fixing(cf.fixing_date(), fixing, True)


def test_same_day_reset_uses_spot() -> None:
    market = _Market(_SEPTEMBER, 0.02, 0.01)
    schedule = _quarterly(_SEPTEMBER, _SEPTEMBER + _3M, _MODIFIED, _FORWARD)
    usd_nominal, spot_fx = 10000000.0, 1.10
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, usd_nominal, _USD, schedule, market.usd_index, 0.0, 1.0,
        usd_nominal / spot_fx, _EUR, schedule, market.eur_index, 0.0, 1.0, False,
    )  # fmt: skip
    _add_fixings(swap, lambda d: d < _SEPTEMBER, 0.02, 0.01)
    swap.set_pricing_engine(market.engine(spot_fx))
    swap.npv()
    assert swap.fx_reset_rates() == [1.0 / spot_fx]


def test_fx_settlement_and_npv_date_consistency() -> None:
    market = _Market(_SEPTEMBER, 0.03, 0.01)
    start = _CALENDAR.advance(_SEPTEMBER, 2, TimeUnit.Days)
    schedule = _quarterly(start, start + _years(2), _MODIFIED, _FORWARD)
    usd_nominal, reference_spot = 10000000.0, 1.10

    def priced(engine: DiscountingMtMCrossCurrencyBasisSwapEngine) -> MtMCrossCurrencyBasisSwap:
        swap = MtMCrossCurrencyBasisSwap(
            _PAY_BASE, usd_nominal, _USD, schedule, market.usd_index, 0.0, 1.0,
            usd_nominal / reference_spot, _EUR, schedule, market.eur_index, 15.0e-4, 1.0, False,
        )  # fmt: skip
        swap.set_pricing_engine(engine)
        return swap

    reference_npv = priced(market.engine(reference_spot)).npv()
    fx_date = _CALENDAR.advance(_SEPTEMBER, 6, TimeUnit.Months)
    settlement_fx = reference_spot * market.eur_curve.discount(fx_date) / market.usd_curve.discount(fx_date)
    tolerance = 1.0e-10 * usd_nominal
    settlement_swap = priced(market.engine(settlement_fx, None, None, fx_date))
    assert __import__('tolspy3').under((settlement_swap.npv()), (reference_npv), (tolerance), False, 'pquantlib/tests/experimental/fx/test_mtm_cross_currency_basis_swap_suite.py:386')

    npv_date = _CALENDAR.advance(_SEPTEMBER, 9, TimeUnit.Months)
    forward_swap = priced(market.engine(reference_spot, None, npv_date))
    discount = market.usd_curve.discount(npv_date)
    assert __import__('tolspy3').under((forward_swap.npv() * discount), (reference_npv), (tolerance), False, 'pquantlib/tests/experimental/fx/test_mtm_cross_currency_basis_swap_suite.py:391')
    _close(forward_swap.npv_date_discount(), discount, 1.0e-10)


def test_seasoned_reset_period_needs_exchange_rate() -> None:
    market = _Market(_SEPTEMBER, 0.02, 0.01)
    schedule = _quarterly(
        Date.from_ymd(11, Month.August, 2018), Date.from_ymd(11, Month.February, 2019), _MODIFIED, _FORWARD
    )
    usd_nominal, spot_fx = 10000000.0, 1.10
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, usd_nominal, _USD, schedule, market.usd_index, 0.0, 1.0,
        usd_nominal / spot_fx, _EUR, schedule, market.eur_index, 0.0, 1.0, True,
    )  # fmt: skip
    swap.set_pricing_engine(market.engine(spot_fx))
    with pytest.raises(LibraryException):
        swap.npv()


def _in_progress() -> Schedule:
    """A single period of three months that started a month ago."""
    start = _CALENDAR.advance(_SEPTEMBER, -1, TimeUnit.Months)
    return _quarterly(start, start + _3M, _MODIFIED, _FORWARD)


def _past_resets(swap: MtMCrossCurrencyBasisSwap) -> list[Date]:
    starts = [cf.accrual_start_date() for cf in swap.resetting_leg() if isinstance(cf, Coupon)]
    return [d for d in starts if d <= _SEPTEMBER]


def test_seasoned_triangulated_reset_matches_constant_notional() -> None:
    market, schedule = _Market(_SEPTEMBER, 0.02, 0.01), _in_progress()
    usd_nominal, spot_fx, eur_basis = 10000000.0, 1.10, 25 * 1.0e-4
    realised_fx = 0.92  # EUR per USD, deliberately not that of the spot
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, usd_nominal, _USD, schedule, market.usd_index, 0.0, 1.0,
        usd_nominal / spot_fx, _EUR, schedule, market.eur_index, eur_basis, 1.0, False,
    )  # fmt: skip
    _add_fixings(swap, lambda d: d <= _SEPTEMBER, 0.021, 0.012)
    usd_gbp = 0.80
    for reset in _past_resets(swap):
        ExchangeRateManager().add(ExchangeRate(_USD, GBPCurrency(), usd_gbp), reset, reset)
        ExchangeRateManager().add(ExchangeRate(GBPCurrency(), _EUR, realised_fx / usd_gbp), reset, reset)
    swap.set_pricing_engine(market.engine(spot_fx))

    reference = ConstNotionalCrossCurrencyBasisSwap(
        usd_nominal, _USD, schedule, market.usd_index, 0.0, 1.0,
        usd_nominal * realised_fx, _EUR, schedule, market.eur_index, eur_basis, 1.0,
    )  # fmt: skip
    reference.set_pricing_engine(
        DiscountingConstNotionalCrossCurrencySwapEngine(
            _USD, market.usd_curve, _EUR, market.eur_curve, SimpleQuote(spot_fx)
        )
    )
    assert __import__('tolspy3').under((swap.npv()), (reference.npv()), (1.0e-6 * usd_nominal), False, 'pquantlib/tests/experimental/fx/test_mtm_cross_currency_basis_swap_suite.py:445')


def _check_seasoned(
    base: tuple[float, Currency, FlatForward, IborIndex, float, float],
    quote: tuple[float, Currency, FlatForward, IborIndex, float, float],
    base_resets: bool,
    market_fx: float,
) -> None:
    """The market quotes units of the quote currency per unit of the base currency.

    ``base`` and ``quote``: notional, currency, curve, index, spread and fixing.
    """
    schedule = _in_progress()
    (n1, ccy1, curve1, index1, spread1, fixing1), (n2, ccy2, curve2, index2, spread2, fixing2) = base, quote
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, n1, ccy1, schedule, index1, spread1, 1.0, n2, ccy2, schedule, index2, spread2, 1.0, base_resets
    )
    _add_fixings(swap, lambda d: d <= _SEPTEMBER, fixing1, fixing2)
    for reset in _past_resets(swap):
        ExchangeRateManager().add(ExchangeRate(ccy1, ccy2, market_fx), reset, reset)
    spot = SimpleQuote(market_fx)
    swap.set_pricing_engine(DiscountingMtMCrossCurrencyBasisSwapEngine(ccy2, curve2, ccy1, curve1, spot))

    reference = ConstNotionalCrossCurrencyBasisSwap(
        n1, ccy1, schedule, index1, spread1, 1.0, n2, ccy2, schedule, index2, spread2, 1.0
    )
    reference.set_pricing_engine(
        DiscountingConstNotionalCrossCurrencySwapEngine(ccy2, curve2, ccy1, curve1, spot)
    )
    assert __import__('tolspy3').under((swap.npv()), (reference.npv()), (1.0e-6 * n2), False, 'pquantlib/tests/experimental/fx/test_mtm_cross_currency_basis_swap_suite.py:475')


def test_seasoned_eur_usd_market_exchange_rate() -> None:
    market = _Market(_SEPTEMBER, 0.02, 0.01)
    eur_notional, market_fx = 10000000.0, 1.10  # USD per EUR
    _check_seasoned(
        (eur_notional, _EUR, market.eur_curve, market.eur_index, 20 * 1.0e-4, 0.011),
        (eur_notional * market_fx, _USD, market.usd_curve, market.usd_index, 0.0, 0.021),
        False,
        market_fx,
    )


def test_seasoned_usd_jpy_market_exchange_rate() -> None:
    market = _Market(_SEPTEMBER, 0.02, 0.01)
    jpy_curve = _flat(_SEPTEMBER, 0.001)
    jpy_notional, market_fx = 1500000000.0, 150.0  # JPY per USD
    _check_seasoned(
        (jpy_notional / market_fx, _USD, market.usd_curve, market.usd_index, 0.0, 0.021),
        (jpy_notional, JPYCurrency(), jpy_curve, JPYLibor(_3M, jpy_curve), 15 * 1.0e-4, 0.0005),
        True,
        market_fx,
    )


def test_seasoned_overnight_legs_match_constant_notional() -> None:
    market, schedule = _Market(_SEPTEMBER, 0.02, 0.01), _in_progress()
    usd_curve, eur_curve = market.usd_curve, market.eur_curve
    usd_index, eur_index = Sofr(usd_curve), Estr(eur_curve)
    usd_nominal, spot_fx, eur_basis = 10000000.0, 1.10, 25 * 1.0e-4
    realised_fx = 0.92  # EUR per USD
    start = _CALENDAR.advance(_SEPTEMBER, -1, TimeUnit.Months)
    for index, fixing in ((usd_index, 0.021), (eur_index, 0.012)):
        for k in range(_SEPTEMBER - start):
            if index.fixing_calendar().is_business_day(start + k):
                index.add_fixing(start + k, fixing, True)
    ExchangeRateManager().add(ExchangeRate(_USD, _EUR, realised_fx), start, start)

    spot = SimpleQuote(spot_fx)
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, usd_nominal, _USD, schedule, usd_index, 0.0, 1.0,
        usd_nominal / spot_fx, _EUR, schedule, eur_index, eur_basis, 1.0, False,
    )  # fmt: skip
    swap.set_pricing_engine(market.engine(spot))
    reference = ConstNotionalCrossCurrencyBasisSwap(
        usd_nominal, _USD, schedule, usd_index, 0.0, 1.0,
        usd_nominal * realised_fx, _EUR, schedule, eur_index, eur_basis, 1.0,
    )  # fmt: skip
    reference.set_pricing_engine(
        DiscountingConstNotionalCrossCurrencySwapEngine(_USD, usd_curve, _EUR, eur_curve, spot)
    )
    assert __import__('tolspy3').under((swap.npv()), (reference.npv()), (1.0e-6 * usd_nominal), False, 'pquantlib/tests/experimental/fx/test_mtm_cross_currency_basis_swap_suite.py:527')

    # only the overnight fixings so far compound into the accrued amount
    coupon = _reset_coupons(swap.resetting_leg())[-1]
    reference_coupon = [cf for cf in reference.leg(1) if isinstance(cf, Coupon)][-1]
    set_fx_reset_pricer(
        swap.resetting_leg(), DiscountingFxResetPricer(_USD, _EUR, usd_curve, eur_curve, spot, False)
    )
    _close(coupon.nominal(), reference_coupon.nominal(), 1.0e-8)
    _close(coupon.accrued_amount(_SEPTEMBER), reference_coupon.accrued_amount(_SEPTEMBER), 1.0e-8)
    _close(coupon.amount(), reference_coupon.amount(), 1.0e-8)


def test_reset_exchange_payment_dates() -> None:
    """The coupons are lagged; the exchanges stay on the adjusted effective and maturity dates."""
    market = _Market(_SEPTEMBER, 0.02, 0.01)
    start = Date.from_ymd(15, Month.September, 2018)  # a Saturday
    end = start + _years(1)
    schedule = _quarterly(start, end, _UNADJUSTED, _FORWARD)
    usd_nominal, spot_fx = 10000000.0, 1.10
    swap = MtMCrossCurrencyBasisSwap(
        _PAY_BASE, usd_nominal, _USD, schedule, market.usd_index, 0.0, 1.0,
        usd_nominal / spot_fx, _EUR, schedule, market.eur_index, 0.0, 1.0, False,
        0, None, 2, 2, _PRECEDING, _PRECEDING,
    )  # fmt: skip
    swap.set_pricing_engine(market.engine(spot_fx))
    swap.npv()

    resetting_leg = swap.leg(swap.resetting_leg_index())
    exchanges, coupons = _reset_exchanges(resetting_leg), _reset_coupons(resetting_leg)
    assert len(exchanges) == len(coupons) + 1
    assert exchanges[0].date() == _CALENDAR.adjust(start, _PRECEDING)
    assert exchanges[-1].date() == _CALENDAR.adjust(end, _PRECEDING)
    for exchange in exchanges[1:-1]:
        reset = exchange.current_reset()
        assert reset is not None
        assert exchange.date() == reset.value_date

    constant = [cf for cf in swap.leg(swap.constant_leg_index()) if isinstance(cf, SimpleCashFlow)]
    assert len(constant) == 2
    assert constant[0].date() == exchanges[0].date()
    assert constant[-1].date() == exchanges[-1].date()
    assert coupons[-1].date() != exchanges[-1].date()
