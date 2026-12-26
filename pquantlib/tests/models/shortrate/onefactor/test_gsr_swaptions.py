"""Gsr against other models and against a simulation, for swaptions on Ibor and overnight rates.

# C++ parity: test-suite/gsr.cpp:66-428 (helpers), 539-637, 703-755 and 757-1140 (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.nonstandard_swap import NonstandardSwap
from pquantlib.instruments.nonstandard_swaption import NonstandardSwaption
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math import elementwise, ieee
from pquantlib.math.array import Array
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.randomnumbers.sobol_rsg import DirectionIntegers, SobolRsg
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.gaussian1d_jamshidian_swaption_engine import (
    Gaussian1dJamshidianSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_nonstandard_swaption_engine import (
    Gaussian1dNonstandardSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import Gaussian1dSwaptionEngine
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_TODAY = Date.from_ymd(30, Month.June, 2025)
_FOLLOWING = BusinessDayConvention.Following
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_ACT_365 = Actual365Fixed()
_SAMPLE_PAIRS = 65536


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _check_close(actual: float, expected: float, percentage: float) -> None:
    """QL_CHECK_CLOSE: the difference in per cent of each of the two numbers."""
    difference = abs(actual - expected)
    assert difference <= percentage / 100.0 * min(abs(actual), abs(expected)), (actual, expected)


def _schedule(start: Date, end: Date, tenor: Period, calendar: Calendar) -> Schedule:
    return Schedule.from_rule(
        start, end, tenor, calendar, _MODIFIED, _MODIFIED, DateGeneration.Forward, False
    )


def _curve(first: float, rise: float, speed: float, years: int) -> InterpolatedZeroCurve:
    times = range(1, years + 1)
    return InterpolatedZeroCurve(
        [_TODAY, *(_TODAY + _years(i) for i in times)],
        [first, *(first + rise * (1.0 - ieee.exp(-i / speed)) for i in times)],
        _ACT_365,
    )


def _gsr(curve: YieldTermStructure, volatility: float) -> Gsr:
    return Gsr(curve, [], [volatility], 0.03, 12.0)


# --- Hull-White without anything of Gsr --------------------------------------------------------------------------


class _HullWhiteStates(NamedTuple):
    """States ``x`` of the zero-mean Ornstein-Uhlenbeck process at ``time``, under the risk-neutral measure."""

    time: float
    x: Array
    reversion: float
    volatility: float

    def bond(self, curve: YieldTermStructure, maturity: Date) -> Array:
        t, a, sigma = self.time, self.reversion, self.volatility
        until = curve.time_from_reference(maturity)
        b = (1.0 - ieee.exp(-a * (until - t))) / a
        shift = sigma * sigma / (2.0 * a * a) * (1.0 - ieee.exp(-a * t)) ** 2
        variance = sigma * sigma / (4.0 * a) * (1.0 - ieee.exp(-2.0 * a * t))
        ratio = curve.discount(until) / curve.discount(t)
        return ratio * elementwise.exp(-b * self.x - b * shift - b * b * variance)

    def floating_rate(self, curve: YieldTermStructure, coupon: FloatingRateCoupon) -> Array:
        if isinstance(coupon, OvernightIndexedCoupon):
            value_dates, interest_dates = coupon.value_dates(), coupon.interest_dates()
            shifted = coupon.apply_observation_shift() and coupon.fixing_days() > 0
            dates = value_dates if shifted else interest_dates
            start, end = value_dates[0], value_dates[-1]
            accrual = coupon.overnight_index().day_counter().year_fraction(dates[0], dates[-1])
        else:
            assert isinstance(coupon, IborCoupon)
            start, end = coupon.fixing_value_date(), coupon.fixing_maturity_date()
            accrual = coupon.spanning_time_index_maturity()
        return (self.bond(curve, start) / self.bond(curve, end) - 1.0) / accrual

    def exercise_value(self, curve: YieldTermStructure, swap: FixedVsFloatingSwap, expiry: Date) -> Array:
        """Payments after the end of a period are discounted from their date, without a convexity adjustment."""
        fixed = np.zeros_like(self.x)
        for coupon in swap.fixed_leg():
            assert isinstance(coupon, FixedRateCoupon)
            assert coupon.accrual_start_date() >= expiry
            fixed += coupon.amount() * self.bond(curve, coupon.date())
        floating = np.zeros_like(self.x)
        for coupon in swap.floating_leg():
            assert isinstance(coupon, FloatingRateCoupon)
            assert coupon.accrual_start_date() >= expiry
            rate = coupon.gearing() * self.floating_rate(curve, coupon) + coupon.spread()
            floating += coupon.nominal() * coupon.accrual_period() * rate * self.bond(curve, coupon.date())
        payer = floating - fixed
        return np.maximum(payer if swap.swap_type() is SwapType.Payer else -payer, 0.0)


def _monte_carlo(
    curve: YieldTermStructure, reversion: float, volatility: float, swap: FixedVsFloatingSwap, expiry: Date
) -> float:
    """The state at expiry and its integral until then have a joint normal distribution, so there are no time steps."""
    t = curve.time_from_reference(expiry)
    a, sigma2 = reversion, volatility * volatility
    decay, decay2 = 1.0 - ieee.exp(-a * t), 1.0 - ieee.exp(-2.0 * a * t)
    std_dev_x = ieee.sqrt(sigma2 / (2.0 * a) * decay2)
    variance_integral = sigma2 / (a * a) * (t - 2.0 * decay / a + decay2 / (2.0 * a))
    loading = sigma2 / (2.0 * a * a) * decay**2 / std_dev_x
    residual = ieee.sqrt(variance_integral - loading * loading)

    sobol = SobolRsg(2, 42, DirectionIntegers.JoeKuoD7)
    inverse = InverseCumulativeNormal()
    z = np.array([[inverse(float(u)) for u in sobol.next_sequence()] for _ in range(_SAMPLE_PAIRS)])
    x = std_dev_x * z[:, 0]
    integral = loading * z[:, 0] + residual * z[:, 1]
    total = 0.0
    for sign in (1.0, -1.0):
        states = _HullWhiteStates(t, sign * x, reversion, volatility)
        discount = curve.discount(t) * elementwise.exp(-sign * integral - 0.5 * variance_integral)
        total += float(np.sum(discount * states.exercise_value(curve, swap, expiry)))
    return total / (2.0 * _SAMPLE_PAIRS)


def _check_against_monte_carlo(curve: YieldTermStructure, swap: FixedVsFloatingSwap, expiry: Date) -> None:
    reversion, volatility = 0.03, 0.009
    swaption = Swaption(swap, EuropeanExercise(expiry))
    swaption.set_pricing_engine(Gaussian1dSwaptionEngine(_gsr(curve, volatility), 128, 8.0))
    calculated = swaption.npv()
    expected = _monte_carlo(curve, reversion, volatility, swap, expiry)
    assert __import__('tolspy3').under((calculated), (expected), (2.0e-6), True, 'pquantlib/tests/models/shortrate/onefactor/test_gsr_swaptions.py:189'), (calculated, expected)


def test_gsr_ibor_swaption_against_monte_carlo() -> None:
    # C++ parity: gsr.cpp:307-354.
    calendar = TARGET()
    curve = _curve(0.02, 0.015, 4.0, 15)
    index = Euribor.six_months(curve)
    expiry = calendar.adjust(_TODAY + _years(2))
    start = calendar.advance(expiry, 2, TimeUnit.Days)
    end = calendar.advance(start, 5, TimeUnit.Years)

    def swap(rate: float) -> VanillaSwap:
        return VanillaSwap(
            SwapType.Payer,
            1.0,
            _schedule(start, end, _years(1), calendar),
            rate,
            Thirty360(Convention.BondBasis),
            _schedule(start, end, Period(6, TimeUnit.Months), calendar),
            index,
            0.0,
            Actual360(),
        )

    probe = swap(0.0)
    probe.set_pricing_engine(DiscountingSwapEngine(curve))
    _check_against_monte_carlo(curve, swap(probe.fair_rate()), expiry)


def _check_sofr_against_monte_carlo(payment_lag: int, lookback: int | None, shift: bool) -> None:
    # C++ parity: gsr.cpp:356-426.
    curve = _curve(0.02, 0.015, 4.0, 15)
    sofr = Sofr(curve)
    calendar = sofr.fixing_calendar()
    expiry = calendar.adjust(_TODAY + _years(2))
    start = calendar.advance(expiry, 10, TimeUnit.Days)
    end = calendar.advance(start, 5, TimeUnit.Years)

    def swap(rate: float) -> OvernightIndexedSwap:
        return OvernightIndexedSwap(
            SwapType.Payer,
            1.0,
            _schedule(start, end, _years(1), calendar),
            rate,
            Actual360(),
            sofr,
            0.0,
            payment_lag,
            _FOLLOWING,
            calendar,
            lookback_days=lookback,
            apply_observation_shift=shift,
        )

    probe = swap(0.0)
    probe.set_pricing_engine(DiscountingSwapEngine(curve))
    result = swap(probe.fair_rate())
    first = result.overnight_leg()[0]
    assert isinstance(first, OvernightIndexedCoupon)
    rate_start = first.accrual_start_date()
    if lookback is not None:
        rate_start = calendar.advance(rate_start, -lookback, TimeUnit.Days)
    assert first.value_dates()[0] == rate_start > expiry
    assert first.date() == calendar.advance(first.accrual_end_date(), payment_lag, TimeUnit.Days, _FOLLOWING)
    _check_against_monte_carlo(curve, result, expiry)


def test_gsr_sofr_swaption_against_monte_carlo() -> None:
    _check_sofr_against_monte_carlo(0, None, False)


def test_gsr_sofr_payment_lag_swaption_against_monte_carlo() -> None:
    _check_sofr_against_monte_carlo(2, None, False)


def test_gsr_sofr_observation_lag_swaption_against_monte_carlo() -> None:
    _check_sofr_against_monte_carlo(0, 5, True)


def test_gsr_sofr_payment_and_observation_lag_swaption_against_monte_carlo() -> None:
    _check_sofr_against_monte_carlo(2, 5, True)


# --- overnight coupons -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("gap_days", [2, 5])
def test_sofr_swaption_observation_conventions(gap_days: int) -> None:
    curve = _curve(0.02, 0.015, 3.0, 12)
    sofr = Sofr(curve)
    calendar = sofr.fixing_calendar()
    engine = Gaussian1dSwaptionEngine(_gsr(curve, 0.008), 128, 8.0)
    expiry = calendar.adjust(_TODAY + _years(2))
    start = calendar.advance(expiry, gap_days, TimeUnit.Days)
    schedule = _schedule(start, calendar.advance(start, 5, TimeUnit.Years), _years(1), calendar)

    def price(lookback: int | None, lockout: int, shift: bool) -> tuple[float, OvernightIndexedSwap]:
        swap = OvernightIndexedSwap(
            SwapType.Payer,
            1.0,
            schedule,
            0.03,
            _ACT_365,
            sofr,
            0.0,
            0,
            _FOLLOWING,
            calendar,
            lookback_days=lookback,
            lockout_days=lockout,
            apply_observation_shift=shift,
        )
        swaption = Swaption(swap, EuropeanExercise(expiry))
        swaption.set_pricing_engine(engine)
        return swaption.npv(), swap

    plain, _ = price(None, 0, False)
    shifted, shifted_swap = price(5, 0, True)
    first = shifted_swap.overnight_leg()[0]
    assert isinstance(first, OvernightIndexedCoupon)
    assert first.value_dates()[0] < first.accrual_start_date()
    # the rate starts before the exercise
    assert first.value_dates()[0] <= expiry
    assert plain > 0.0
    assert shifted > 0.0
    assert abs(shifted - plain) > 1.0e-8
    # these two are approximated by the same ratio of bonds
    for value, _ in (price(5, 0, False), price(5, 2, True)):
        assert math.isfinite(value)
        assert value > 0.0


def _shifted_swap(
    start: Date, end: Date, swap_type: SwapType, sofr: Sofr, day_counter: DayCounter
) -> OvernightIndexedSwap:
    calendar = sofr.fixing_calendar()
    return OvernightIndexedSwap(
        swap_type,
        1.0,
        _schedule(start, end, Period(3, TimeUnit.Months), calendar),
        0.03,
        day_counter,
        sofr,
        0.0,
        0,
        _FOLLOWING,
        calendar,
        lookback_days=5,
        apply_observation_shift=True,
    )


def test_sofr_swaption_observation_shift_normalization() -> None:
    """The rate is over the shifted days, the payment over the days of the period: both have to be used."""
    day_counter = Actual360()
    curve = _curve(0.02, 0.015, 3.0, 12)
    sofr = Sofr(curve)
    calendar = sofr.fixing_calendar()

    # one period with different numbers of days, observed after the exercise
    for week in range(26, 130):
        start = calendar.advance(_TODAY, week, TimeUnit.Weeks)
        end = calendar.advance(start, 3, TimeUnit.Months)
        expiry = calendar.advance(start, -3, TimeUnit.Weeks)
        coupon = _shifted_swap(start, end, SwapType.Payer, sofr, day_counter).overnight_leg()[0]
        assert isinstance(coupon, OvernightIndexedCoupon)
        first, last = coupon.value_dates()[0], coupon.value_dates()[-1]
        accrual, observed = coupon.accrual_period(), day_counter.year_fraction(first, last)
        if abs(accrual - observed) > 1.0e-3 and first > expiry:
            break
    else:
        pytest.fail("no period with different numbers of days")
    growth = curve.discount(first) / curve.discount(last) - 1.0
    assert abs(growth * (1.0 - accrual / observed) * curve.discount(coupon.date())) > 5.0e-5

    forward = _shifted_swap(start, end, SwapType.Payer, sofr, day_counter)
    forward.set_pricing_engine(DiscountingSwapEngine(curve))
    engine = Gaussian1dSwaptionEngine(_gsr(curve, 0.008), 128, 8.0)
    values: list[float] = []
    for swap_type in (SwapType.Payer, SwapType.Receiver):
        swaption = Swaption(
            _shifted_swap(start, end, swap_type, sofr, day_counter), EuropeanExercise(expiry)
        )
        swaption.set_pricing_engine(engine)
        values.append(swaption.npv())
    assert __import__('tolspy3').under((values[0] - values[1]), (forward.npv()), (1.0e-5), True, 'pquantlib/tests/models/shortrate/onefactor/test_gsr_swaptions.py:375')


def test_overnight_index_underlying_with_ibor_coupons() -> None:
    """The coupons of a vanilla swap have one fixing, also with an overnight index."""
    curve = FlatForward.from_rate(_TODAY, 0.03, _ACT_365)
    sofr = Sofr(curve)
    calendar = sofr.fixing_calendar()
    expiry = calendar.adjust(_TODAY + _years(2))
    start = calendar.advance(expiry, 2, TimeUnit.Days)
    schedule = _schedule(start, calendar.advance(start, 5, TimeUnit.Years), _years(1), calendar)
    one_day = IborIndex(
        "SOFR-like",
        Period(1, TimeUnit.Days),
        sofr.fixing_days(),
        sofr.currency(),
        calendar,
        _FOLLOWING,
        False,
        sofr.day_counter(),
        curve,
    )
    engine = Gaussian1dSwaptionEngine(_gsr(curve, 0.008), 128, 8.0)
    values: list[float] = []
    for index in (sofr, one_day):
        swap = VanillaSwap(
            SwapType.Payer, 1.0, schedule, 0.03, _ACT_365, schedule, index, 0.0, _ACT_365
        )
        assert not isinstance(swap.floating_leg()[0], OvernightIndexedCoupon)
        swaption = Swaption(swap, EuropeanExercise(expiry))
        swaption.set_pricing_engine(engine)
        values.append(swaption.npv())
    assert __import__('tolspy3').under((values[0]), (values[1]), (1.0e-10), True, 'pquantlib/tests/models/shortrate/onefactor/test_gsr_swaptions.py:407')


def test_sofr_swaption_payment_lag() -> None:
    curve = _curve(0.025, 0.01, 3.0, 12)
    sofr = Sofr(curve)
    calendar = sofr.fixing_calendar()
    expiry = calendar.adjust(_TODAY + _years(3))
    start = calendar.advance(expiry, 2, TimeUnit.Days)
    schedule = _schedule(start, calendar.advance(start, 5, TimeUnit.Years), _years(1), calendar)
    discounting = DiscountingSwapEngine(curve)
    exercise = EuropeanExercise(expiry)

    def check_payment_dates(leg: Sequence[CashFlow]) -> None:
        for coupon in leg:
            assert isinstance(coupon, OvernightIndexedCoupon)
            paid = calendar.advance(coupon.accrual_end_date(), 2, TimeUnit.Days, _FOLLOWING)
            assert coupon.date() == paid > coupon.accrual_end_date()

    def standard(rate: float) -> OvernightIndexedSwap:
        result = OvernightIndexedSwap(
            SwapType.Payer, 1.0, schedule, rate, _ACT_365, sofr, 0.0, 2, _FOLLOWING, calendar
        )
        result.set_pricing_engine(discounting)
        return result

    fair_rate = standard(0.0).fair_rate()
    swap = standard(fair_rate)
    assert abs(swap.npv()) < 1.0e-12
    check_payment_dates(swap.overnight_leg())

    gsr = _gsr(curve, 0.008)
    swaption = Swaption(swap, exercise)
    swaption.set_pricing_engine(Gaussian1dSwaptionEngine(gsr, 128, 8.0))
    gaussian = swaption.npv()
    swaption.set_pricing_engine(Gaussian1dJamshidianSwaptionEngine(gsr))
    _check_close(swaption.npv(), gaussian, 0.2)

    def price(underlying: NonstandardSwap) -> float:
        option = NonstandardSwaption(underlying, exercise)
        option.set_pricing_engine(
            Gaussian1dNonstandardSwaptionEngine(gsr, 128, 8.0, True, False, None, curve)
        )
        return option.npv()

    converted = NonstandardSwap.from_swap(swap)
    converted.set_pricing_engine(discounting)
    assert converted.payment_lag() == 2
    assert __import__('tolspy3').under((converted.npv()), (swap.npv()), (1.0e-12), True, 'pquantlib/tests/models/shortrate/onefactor/test_gsr_swaptions.py:455')
    _check_close(price(converted), gaussian, 0.2)

    coupons = range(len(schedule) - 1)

    def variable(scale: float) -> NonstandardSwap:
        return NonstandardSwap(
            SwapType.Payer,
            [scale * (1.0 - 0.05 * i) for i in coupons],
            [scale * (1.0 - 0.04 * i) for i in coupons],
            schedule,
            [fair_rate for _ in coupons],
            _ACT_365,
            schedule,
            sofr,
            [1.0 for _ in coupons],
            [0.0001 * i for i in coupons],
            _ACT_365,
            False,
            False,
            _FOLLOWING,
            2,
            calendar,
        )

    underlying = variable(1.0)
    underlying.set_pricing_engine(discounting)
    assert math.isfinite(underlying.npv())
    check_payment_dates(underlying.floating_leg())
    payer = price(underlying)
    assert math.isfinite(payer)
    assert payer >= 0.0
    _check_close(price(variable(2.0)), 2.0 * payer, 1.0e-6)


# --- the same model as Hull-White --------------------------------------------------------------------------------


def _ibor_swaption(curve: YieldTermStructure) -> Swaption:
    expiry = TARGET().advance(_TODAY, 5, TimeUnit.Years)
    index = EuriborSwapIsdaFixA(_years(10), curve)
    swap = (
        MakeVanillaSwap(_years(10), index.ibor_index())
        .with_fixed_rate(index.fixing(expiry))
        .with_effective_date(index.value_date(expiry))
        .with_fixed_leg_calendar(index.fixing_calendar())
        .with_fixed_leg_day_count(index.day_counter())
        .with_fixed_leg_tenor(index.fixed_leg_tenor())
        .with_fixed_leg_convention(index.fixed_leg_convention())
        .with_fixed_leg_termination_date_convention(index.fixed_leg_convention())
    )()
    return Swaption(swap, EuropeanExercise(expiry))


def test_gsr_model() -> None:
    # C++ parity: gsr.cpp:539-637.
    curve = FlatForward.from_rate(None, 0.03, _ACT_365, settlement_days=0, calendar=TARGET())
    steps = [_TODAY + Period(6 * i, TimeUnit.Months) for i in range(1, 60)]
    model = Gsr(curve, [], [0.01], [0.01], 50.0)
    stepped = Gsr(curve, steps, [0.01] * 60, [0.01] * 60, 50.0)
    hull_white = HullWhite(curve, 0.01, 0.01)

    process = model.state_process()
    for i in range(10):
        w = 0.1 + 5.0 * i
        mean, deviation = process.expectation_1d(0.0, 0.0, w), process.std_deviation_1d(0.0, 0.0, w)
        t = w + 0.1
        while t <= 50.0:
            for k in range(-10, 11):
                x = 0.01 * k
                y = (x - mean) / deviation
                expected = hull_white.discount_bond(w, t, x + 0.03)
                for gsr in (model, stepped):
                    assert __import__('tolspy3').under((gsr.zerobond(t, w, y)), (expected), (1.0e-8), False, 'pquantlib/tests/models/shortrate/onefactor/test_gsr_swaptions.py:528'), (w, t, x)
            t += 2.5

    swaption = _ibor_swaption(curve)
    nonstandard = NonstandardSwaption.from_swaption(swaption)
    swaption.set_pricing_engine(JamshidianSwaptionEngine(hull_white, curve))
    expected = swaption.npv()
    nonstandard.set_pricing_engine(Gaussian1dNonstandardSwaptionEngine(model, 64, 7.0, True, False))
    assert __import__('tolspy3').under((nonstandard.npv()), (expected), (0.00005), False, 'pquantlib/tests/models/shortrate/onefactor/test_gsr_swaptions.py:536')
    for engine in (
        Gaussian1dSwaptionEngine(model, 64, 7.0, True, False),
        Gaussian1dJamshidianSwaptionEngine(model),
    ):
        swaption.set_pricing_engine(engine)
        assert __import__('tolspy3').under((swaption.npv()), (expected), (0.00005), False, 'pquantlib/tests/models/shortrate/onefactor/test_gsr_swaptions.py:542')


def test_gsr_model_quote_update() -> None:
    # C++ parity: gsr.cpp:703-755.
    rate = SimpleQuote(0.03)
    curve = FlatForward(None, rate, _ACT_365, settlement_days=0, calendar=TARGET())
    model = Gsr(curve, [], [0.01], [0.01], 50.0)
    swaption = _ibor_swaption(curve)
    swaption.set_pricing_engine(Gaussian1dSwaptionEngine(model, 64, 7.0, True, False))
    before = swaption.npv()
    rate.set_value(0.04)
    assert abs(before - swaption.npv()) > 0.01
