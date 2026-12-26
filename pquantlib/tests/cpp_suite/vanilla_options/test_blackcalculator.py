"""The Black calculator: values, greeks, parity and the limits without volatility.

# C++ parity: test-suite/blackcalculator.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator

_CALL, _PUT = OptionType.Call, OptionType.Put


def test_black_calculator_basic_values() -> None:
    tolerance = 1e-8
    failures: list[str] = []
    for option_type, strike, forward, std_dev, discount, expected in (
        (_CALL, 100.0, 100.0, 0.20, 1.0, 7.9655674554058038),  # at the money
        (_PUT, 100.0, 100.0, 0.20, 1.0, 7.9655674554058038),
        (_CALL, 90.0, 100.0, 0.20, 1.0, 13.589108116054803),  # in the money
        (_PUT, 110.0, 100.0, 0.20, 1.0, 14.292010941409899),
        (_CALL, 110.0, 100.0, 0.20, 1.0, 4.2920109414098846),  # out of the money
        (_PUT, 90.0, 100.0, 0.20, 1.0, 3.5891081160548062),
        (_CALL, 100.0, 100.0, 0.0, 1.0, 0.0),  # no volatility
        (_PUT, 100.0, 100.0, 0.0, 1.0, 0.0),
    ):
        name = f"{option_type.name} {strike}, standard deviation {std_dev}"
        value = BlackCalculator.from_type_strike(option_type, strike, forward, std_dev, discount).value()
        with_payoff = BlackCalculator(
            PlainVanillaPayoff(option_type, strike), forward, std_dev, discount
        ).value()
        if not abs(value - with_payoff) <= tolerance:
            failures.append(f"{name}: {value} with type and strike, {with_payoff} with a payoff")
        if not abs(value - expected) <= tolerance:
            failures.append(f"{name}: {value}, expected {expected}")
        if std_dev == 0.0:
            intrinsic = discount * max(0.0, forward - strike if option_type == _CALL else strike - forward)
            if not abs(value - intrinsic) <= tolerance:
                failures.append(f"{name}: {value}, intrinsic value {intrinsic}")
        if not value >= -tolerance:
            failures.append(f"{name}: {value} is negative")
    assert failures == []


def test_black_calculator_greeks() -> None:
    spot, maturity = 98.0, 1.0
    calculator = BlackCalculator.from_type_strike(_CALL, 105.0, 100.0, 0.20, 0.95)
    failures = [
        f"{name}: {calculated}, expected {expected}"
        for name, calculated, expected in (
            ("delta", calculator.delta(spot), 0.42921547913932068),
            ("forward delta", calculator.delta_forward(), 0.42063116955653351),
            ("gamma", calculator.gamma(spot), 0.019527733248736884),
            ("forward gamma", calculator.gamma_forward(), 0.018754435012086908),
            ("theta", calculator.theta(spot, maturity), -4.31290436588883),
            ("vega", calculator.vega(maturity), 37.508870024173795),
            ("rho", calculator.rho(maturity), 36.452803157675653),
            ("elasticity", calculator.elasticity(spot), 7.4974624362037323),
            ("forward elasticity", calculator.elasticity_forward(), 7.4974624362037199),
            ("cash probability", calculator.itm_cash_probability(), 0.36544163566592136),
            ("asset probability", calculator.itm_asset_probability(), 0.44276965216477238),
            ("dividend rho", calculator.dividend_rho(maturity), -42.063116955653371),
            ("strike sensitivity", calculator.strike_sensitivity(), -0.34716955388262527),
            ("strike gamma", calculator.strike_gamma(), 0.017010825407788574),
            ("vanna", calculator.vanna(spot, maturity), 0.65822482825836837),
            ("volga", calculator.volga(maturity), 9.2856964243177753),
        )
        if not abs(calculated - expected) <= 1e-6
    ]
    assert failures == []


def test_black_calculator_put_call_parity() -> None:
    forward, strike, std_dev, discount = 100.0, 105.0, 0.25, 0.95
    call = BlackCalculator.from_type_strike(_CALL, strike, forward, std_dev, discount).value()
    put = BlackCalculator.from_type_strike(_PUT, strike, forward, std_dev, discount).value()
    assert abs((call - put) - discount * (forward - strike)) <= 1e-10


def test_black_calculator_edge_cases() -> None:
    def call(strike: float, std_dev: float) -> float:
        return BlackCalculator.from_type_strike(_CALL, strike, 100.0, std_dev, 1.0).value()

    tolerance = 1e-10
    assert abs(call(100.0, 0.0)) <= tolerance, "no volatility"
    assert abs(call(100.0, 2.0) - 68.268949213708595) <= tolerance, "very high volatility"
    assert call(50.0, 0.20) >= 100.0 - 50.0 - tolerance, "deep in the money"
    assert 0.0 <= call(150.0, 0.20) <= 10.0, "deep out of the money"


def test_black_calculator_numerical_derivatives() -> None:
    forward, strike, std_dev, discount, maturity = 100.0, 100.0, 0.20, 0.95, 1.0
    bump = 1e-4

    def calculator(f: float, s: float) -> BlackCalculator:
        return BlackCalculator.from_type_strike(_CALL, strike, f, s, discount)

    base = calculator(forward, std_dev)
    up, down = calculator(forward + bump, std_dev), calculator(forward - bump, std_dev)
    vol_up, vol_down = calculator(forward, std_dev + bump), calculator(forward, std_dev - bump)
    failures = [
        f"{name}: {analytical}, by differences {(high - low) / (2.0 * bump)}"
        for name, analytical, high, low in (
            ("delta", base.delta_forward(), up.value(), down.value()),
            ("gamma", base.gamma_forward(), up.delta_forward(), down.delta_forward()),
            ("vanna", base.vanna(forward, maturity), up.vega(maturity), down.vega(maturity)),
            ("volga", base.volga(maturity), vol_up.vega(maturity), vol_down.vega(maturity)),
        )
        if not abs(analytical - (high - low) / (2.0 * bump)) <= 1e-3
    ]
    assert failures == []


def test_black_calculator_zero_volatility_greeks() -> None:
    tolerance = 1e-10
    forward, discount, spot, maturity = 100.0, 1.0, 98.0, 1.0
    failures: list[str] = []
    for option_type, strike in (
        (_CALL, 90.0),
        (_PUT, 110.0),
        (_CALL, 100.0),
        (_PUT, 100.0),
        (_CALL, 110.0),
        (_PUT, 90.0),
    ):
        calculator = BlackCalculator.from_type_strike(option_type, strike, forward, 0.0, discount)
        greeks = {
            "forward delta": calculator.delta_forward(),
            "delta": calculator.delta(spot),
            "forward gamma": calculator.gamma_forward(),
            "gamma": calculator.gamma(spot),
            "vega": calculator.vega(maturity),
            "theta": calculator.theta(spot, maturity),
            "rho": calculator.rho(maturity),
            "dividend rho": calculator.dividend_rho(maturity),
            "strike sensitivity": calculator.strike_sensitivity(),
            "strike gamma": calculator.strike_gamma(),
            "vanna": calculator.vanna(spot, maturity),
            "volga": calculator.volga(maturity),
        }
        failures += [
            f"{name} of the {option_type.name} {strike} is {value}"
            for name, value in greeks.items()
            if not math.isfinite(value)
        ]
        failures += [
            f"{name} of the {option_type.name} {strike} is {greeks[name]} and not zero"
            for name in ("forward gamma", "gamma", "vega", "vanna", "volga")
            if not abs(greeks[name]) <= tolerance
        ]
        if option_type == _CALL:
            delta = greeks["forward delta"]
            if strike < forward * 0.95 and not 0.99 <= delta <= 1.01:
                failures.append(f"forward delta {delta} of a call in the money")
            if strike > forward * 1.05 and not abs(delta) <= tolerance:
                failures.append(f"forward delta {delta} of a call out of the money")
    assert failures == []

    small_vol = BlackCalculator.from_type_strike(_CALL, 100.0, forward, 1e-12, discount)
    assert all(
        math.isfinite(x)
        for x in (small_vol.delta_forward(), small_vol.gamma_forward(), small_vol.vega(maturity))
    )
    assert abs(small_vol.delta_forward() - discount * 0.5) <= 0.1
