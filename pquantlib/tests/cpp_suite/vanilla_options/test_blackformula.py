"""Black and Bachelier formulas: implied volatilities and derivatives by the forward.

# C++ parity: test-suite/blackformula.cpp (v1.44.1).

Its other cases are in ``tests/pricingengines/test_black_formula.py``. The port has no overloads that take a payoff,
so option type and strike are passed where C++ passes a payoff.
"""

from __future__ import annotations

import itertools
import math

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula,
    bachelier_black_formula_forward_derivative,
    bachelier_black_formula_implied_vol,
    bachelier_black_formula_implied_vol_choi,
    black_formula,
    black_formula_forward_derivative,
    black_formula_implied_std_dev_approximation_rs,
    black_formula_implied_std_dev_chambers,
    black_formula_implied_std_dev_li_rs,
)
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_CALL, _PUT = OptionType.Call, OptionType.Put


def test_bachelier_implied_vol() -> None:
    forward, bp_vol, tte, discount = 1.0, 0.01, 10.0, 0.95
    std_dev = bp_vol * math.sqrt(tte)
    failures: list[str] = []
    for i in (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0):
        strike = forward - i * bp_vol * math.sqrt(tte)
        premium = bachelier_black_formula(_CALL, strike, forward, std_dev, discount)
        choi = bachelier_black_formula_implied_vol_choi(_CALL, strike, forward, tte, premium, discount)
        if not abs(bp_vol - choi) <= 1.0e-12:
            failures.append(f"strike {strike}: {choi} by the approximation of Choi")
        exact = bachelier_black_formula_implied_vol(_CALL, strike, forward, tte, premium, discount)
        if not abs(bp_vol - exact) <= 1.0e-15:
            failures.append(f"strike {strike}: {exact} by the exact inversion")
    assert failures == []


def test_chambers_implied_vol() -> None:
    failures: list[str] = []
    for option_type, displacement, forward, strike, std_dev, discount in itertools.product(
        (_CALL, _PUT),
        (0.0000, 0.0010, 0.0050, 0.0100, 0.0200),
        (-0.0010, 0.0000, 0.0050, 0.0100, 0.0200, 0.0500),
        (-0.0100, -0.0050, -0.0010, 0.0000, 0.0010, 0.0050, 0.0100, 0.0200, 0.0500, 0.1000),
        (0.10, 0.15, 0.20, 0.30, 0.50, 0.60, 0.70, 0.80, 1.00, 1.50, 2.00),
        (1.00, 0.95, 0.80, 1.10),
    ):
        if not (forward + displacement > 0.0 and strike + displacement > 0.0):
            continue
        premium = black_formula(option_type, strike, forward, std_dev, discount, displacement)
        atm_premium = black_formula(option_type, forward, forward, std_dev, discount, displacement)
        implied = black_formula_implied_std_dev_chambers(
            option_type, strike, forward, premium, atm_premium, discount, displacement
        )
        moneyness = (strike + displacement) / (forward + displacement)
        if moneyness > 1.0:
            moneyness = 1.0 / moneyness
        if not (implied - std_dev) / std_dev * moneyness <= 5.0e-4:
            failures.append(
                f"{option_type.name}, displacement {displacement}, forward {forward}, strike {strike}, "
                f"discount {discount}: {implied}, expected {std_dev}"
            )
    assert failures == []


def test_radoicic_stefanica_implied_vol() -> None:
    maturity, forward, vol = 1.7, 100.0, 0.3
    df = math.exp(-0.1 * maturity)
    std_dev = vol * math.sqrt(maturity)
    failures: list[str] = []
    for strike in (50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0, 300.0):
        for option_type in (_CALL, _PUT):
            value = black_formula(option_type, strike, forward, std_dev, df)
            estimate = black_formula_implied_std_dev_approximation_rs(
                option_type, strike, forward, value, df
            ) / math.sqrt(maturity)
            if not abs(estimate - vol) <= 0.02:
                failures.append(f"{option_type.name} {strike}: {estimate}, expected {vol}")
    assert failures == []


def test_radoicic_stefanica_lower_bound() -> None:
    # figure 3.1 of J. Gatheral, I. Matic, R. Radoicic, D. Stefanica, "Tighter Bounds for Implied Volatility",
    # https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2922742
    forward, k = 1.0, 1.2
    strike = math.exp(k) * forward
    failures: list[str] = []
    s = 0.17
    while s < 2.9:
        premium = black_formula(_CALL, strike, forward, s)
        estimate = black_formula_implied_std_dev_approximation_rs(_CALL, strike, forward, premium)
        error = s - estimate
        if not abs(error) <= 0.05:
            failures.append(f"standard deviation {s}: {estimate}")
        if premium > 1e-6 and error < 0.0:
            failures.append(f"standard deviation {s}: {estimate} is not a lower bound")
        s += 0.01
    assert failures == []


def test_implied_vol_adaptive_successive_over_relaxation() -> None:
    day_counter = Actual365Fixed()
    today = Date.from_ymd(12, Month.July, 2017)
    ObservableSettings().evaluation_date = today
    exercise_date = today + Period(15, TimeUnit.Months)
    df = flat_rate(0.10, day_counter).discount(exercise_date)
    std_dev = 0.20 * math.sqrt(day_counter.year_fraction(today, exercise_date))
    forward = 100 * flat_rate(0.06, day_counter).discount(exercise_date) / df
    tolerance = 1e-8
    failures: list[str] = []
    for strike, option_type, displacement in itertools.product(
        (50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0),
        (_CALL, _PUT),
        (0.0, 25.0, 50.0, 100.0),
    ):
        value = black_formula(option_type, strike, forward, std_dev, df, displacement)
        implied = black_formula_implied_std_dev_li_rs(
            option_type, strike, forward, value, df, displacement, None, 1.0, tolerance, 100
        )
        if not abs(implied - std_dev) <= 10 * tolerance:
            failures.append(
                f"{option_type.name} {strike}, displacement {displacement}: {implied}, expected {std_dev}"
            )
    assert failures == []


_FORWARD, _DISCOUNT = 1.0, 0.95


def _check_between(
    name: str, delta: float, bumped_delta: float, premium: float, bumped_premium: float
) -> list[str]:
    """By the mean value theorem the difference quotient of a function that is monotonic in the area of the
    bump lies between the derivatives at both ends."""
    approximated = (bumped_premium - premium) / 0.0001
    epsilon = 1.0e-10
    if max(delta, bumped_delta) + epsilon > approximated > min(delta, bumped_delta) - epsilon:
        return []
    return [f"{name}: {delta}, by differences {approximated}"]


def _check_black_formula_forward_derivative(strikes: tuple[float, ...], vol: float) -> None:
    std_dev = vol * math.sqrt(10.0)
    displacement = 0.01
    bumped = _FORWARD + 0.0001
    failures: list[str] = []
    for option_type, strike in itertools.product((_CALL, _PUT), strikes):
        failures += _check_between(
            f"{option_type.name} {strike}",
            *(
                black_formula_forward_derivative(option_type, strike, f, std_dev, _DISCOUNT, displacement)
                for f in (_FORWARD, bumped)
            ),
            *(
                black_formula(option_type, strike, f, std_dev, _DISCOUNT, displacement)
                for f in (_FORWARD, bumped)
            ),
        )
    assert failures == []


def test_black_formula_forward_derivative() -> None:
    _check_black_formula_forward_derivative((0.1, 0.5, 1.0, 2.0, 3.0), 0.1)


def test_black_formula_forward_derivative_with_zero_strike() -> None:
    _check_black_formula_forward_derivative((0.0,), 0.1)


def test_black_formula_forward_derivative_with_zero_volatility() -> None:
    _check_black_formula_forward_derivative((0.1, 0.5, 1.0, 2.0, 3.0), 0.0)


def _check_bachelier_forward_derivative(vol: float) -> None:
    std_dev = vol * math.sqrt(10.0)
    bumped = _FORWARD + 0.0001
    failures: list[str] = []
    for option_type, strike in itertools.product(
        (_CALL, _PUT), (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
    ):
        failures += _check_between(
            f"{option_type.name} {strike}",
            *(
                bachelier_black_formula_forward_derivative(option_type, strike, f, std_dev, _DISCOUNT)
                for f in (_FORWARD, bumped)
            ),
            *(
                bachelier_black_formula(option_type, strike, f, std_dev, _DISCOUNT)
                for f in (_FORWARD, bumped)
            ),
        )
    assert failures == []


def test_bachelier_black_formula_forward_derivative() -> None:
    _check_bachelier_forward_derivative(0.001)


def test_bachelier_black_formula_forward_derivative_with_zero_volatility() -> None:
    _check_bachelier_forward_derivative(0.0)
