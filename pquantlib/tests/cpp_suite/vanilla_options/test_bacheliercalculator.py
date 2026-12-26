"""The Bachelier calculator: values, greeks, parity and the limits without volatility.

# C++ parity: test-suite/bacheliercalculator.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.bachelier_calculator import BachelierCalculator
from pquantlib.pricingengines.black_calculator import BlackCalculator

_CALL, _PUT = OptionType.Call, OptionType.Put


def test_bachelier_calculator_basic_values() -> None:
    tolerance = 1e-8
    failures: list[str] = []
    for option_type, strike, forward, std_dev, discount, expected in (
        (_CALL, 100.0, 100.0, 20.0, 1.0, 7.9788456080286538),  # at the money
        (_PUT, 100.0, 100.0, 20.0, 1.0, 7.9788456080286538),
        (_CALL, 90.0, 100.0, 20.0, 1.0, 13.955931148026121),  # in the money
        (_PUT, 110.0, 100.0, 20.0, 1.0, 13.955931148026121),
        (_CALL, 110.0, 100.0, 20.0, 1.0, 3.9559311480261217),  # out of the money
        (_PUT, 90.0, 100.0, 20.0, 1.0, 3.9559311480261217),
        (_CALL, 100.0, 100.0, 0.0, 1.0, 0.0),  # no volatility
        (_PUT, 100.0, 100.0, 0.0, 1.0, 0.0),
        (_CALL, 0.0, 100.0, 20.0, 1.0, 100.00000106923312),  # zero strike
    ):
        name = f"{option_type.name} {strike}, standard deviation {std_dev}"
        value = BachelierCalculator.from_type_strike(option_type, strike, forward, std_dev, discount).value()
        with_payoff = BachelierCalculator(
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


def test_bachelier_calculator_greeks() -> None:
    spot, maturity = 98.0, 1.0
    calculator = BachelierCalculator.from_type_strike(_CALL, 105.0, 100.0, 20.0, 0.95)
    failures = [
        f"{name}: {calculated}, expected {expected}"
        for name, calculated, expected in (
            ("delta", calculator.delta(spot), 0.38900917408288),
            ("forward delta", calculator.delta_forward(), 0.38122899060122245),
            ("gamma", calculator.gamma(spot), 0.019124047842706517),
            ("forward gamma", calculator.gamma_forward(), 0.018366735548135338),
            ("theta", calculator.theta(spot, maturity), -4.3159316452046594),
            ("vega", calculator.vega(maturity), 0.36733471096270676),
            ("rho", calculator.rho(maturity), 32.682349793874224),
            ("elasticity", calculator.elasticity(spot), 7.0071783554334042),
            ("forward elasticity", calculator.elasticity_forward(), 7.0071783554334051),
            ("cash probability", calculator.itm_cash_probability(), 0.4012936743170763),
            ("asset probability", calculator.itm_asset_probability(), 0.4012936743170763),
            ("dividend rho", calculator.dividend_rho(maturity), -38.122899060122243),
            ("strike sensitivity", calculator.strike_sensitivity(), -0.38122899060122245),
            ("strike gamma", calculator.strike_gamma(), 0.018366735548135338),
            ("vanna", calculator.vanna(maturity), 0.0048333514600356151),
            ("volga", calculator.volga(maturity), 0.0011479209717584586),
        )
        if not abs(calculated - expected) <= 1e-6
    ]
    assert failures == []


def test_bachelier_calculator_put_call_parity() -> None:
    forward, strike, std_dev, discount = 100.0, 105.0, 25.0, 0.95
    call = BachelierCalculator.from_type_strike(_CALL, strike, forward, std_dev, discount).value()
    put = BachelierCalculator.from_type_strike(_PUT, strike, forward, std_dev, discount).value()
    assert abs((call - put) - discount * (forward - strike)) <= 1e-10


def test_bachelier_calculator_edge_cases() -> None:
    def call(strike: float, forward: float, std_dev: float) -> float:
        return BachelierCalculator.from_type_strike(_CALL, strike, forward, std_dev, 1.0).value()

    tolerance = 1e-8
    assert abs(call(100.0, 100.0, 0.0)) <= tolerance, "no volatility"
    assert abs(call(100.0, 100.0, 200.0) - 79.788456080286537) <= tolerance, "very high volatility"
    # negative strikes and forwards are valid in this model
    assert call(-50.0, 100.0, 20.0) >= 100.0 - (-50.0) - 10.0, "negative strike"
    assert call(50.0, -100.0, 20.0) >= -100.0 - 50.0 + 10.0, "negative forward"
    assert call(50.0, 100.0, 20.0) >= 100.0 - 50.0 - tolerance, "deep in the money"
    assert abs(call(150.0, 100.0, 20.0) - 0.040082743582562863) <= tolerance, "deep out of the money"


def test_bachelier_calculator_numerical_derivatives() -> None:
    forward, strike, std_dev, discount, maturity = 100.0, 100.0, 20.0, 0.95, 1.0
    bump = 1e-4

    def calculator(f: float, s: float) -> BachelierCalculator:
        return BachelierCalculator.from_type_strike(_CALL, strike, f, s, discount)

    base = calculator(forward, std_dev)
    up, down = calculator(forward + bump, std_dev), calculator(forward - bump, std_dev)
    vol_up, vol_down = calculator(forward, std_dev + bump), calculator(forward, std_dev - bump)
    failures = [
        f"{name}: {analytical}, by differences {numerical}"
        for name, analytical, numerical in (
            ("delta", base.delta_forward(), (up.value() - down.value()) / (2.0 * bump)),
            ("gamma", base.gamma_forward(), (up.delta_forward() - down.delta_forward()) / (2.0 * bump)),
            (
                "vega",
                base.vega(maturity),
                (vol_up.value() - vol_down.value()) / (2.0 * bump) * math.sqrt(maturity),
            ),
            ("vanna", base.vanna(maturity), (up.vega(maturity) - down.vega(maturity)) / (2.0 * bump)),
            ("volga", base.volga(maturity), (vol_up.vega(maturity) - vol_down.vega(maturity)) / (2.0 * bump)),
        )
        if not abs(analytical - numerical) <= 1e-3
    ]
    assert failures == []


def test_bachelier_calculator_against_analytical_formula() -> None:
    forward, strike, std_dev, discount = 100.0, 95.0, 15.0, 0.98
    calculated = BachelierCalculator.from_type_strike(_CALL, strike, forward, std_dev, discount).value()
    d = (forward - strike) / std_dev
    analytical = discount * (
        (forward - strike) * CumulativeNormalDistribution()(d) + std_dev * NormalDistribution()(d)
    )
    assert abs(calculated - analytical) <= 1e-10


def test_bachelier_calculator_zero_volatility_greeks() -> None:
    tolerance = 1e-10
    forward, discount, spot, maturity = 100.0, 1.0, 98.0, 1.0
    failures: list[str] = []
    for option_type, strike in (
        (_CALL, 90.0),
        (_PUT, 110.0),
        (_CALL, 100.0),
        (_PUT, 100.0),
        (_CALL, 90.0),
        (_PUT, 110.0),
        (_CALL, -10.0),
        (_PUT, 200.0),
    ):
        calculator = BachelierCalculator.from_type_strike(option_type, strike, forward, 0.0, discount)
        results = {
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
            "cash probability": calculator.itm_cash_probability(),
            "asset probability": calculator.itm_asset_probability(),
            "vanna": calculator.vanna(maturity),
            "volga": calculator.volga(maturity),
        }
        failures += [
            f"{name} of the {option_type.name} {strike} is {value}"
            for name, value in results.items()
            if not math.isfinite(value)
        ]
        failures += [
            f"{name} of the {option_type.name} {strike} is {results[name]} and not zero"
            for name in ("forward gamma", "gamma", "vega", "vanna", "volga")
            if not abs(results[name]) <= tolerance
        ]
        if option_type == _CALL:
            delta = results["forward delta"]
            if strike < forward - 5.0 and not 0.99 <= delta <= 1.01:
                failures.append(f"forward delta {delta} of a call in the money")
            if strike > forward + 5.0 and not abs(delta) <= tolerance:
                failures.append(f"forward delta {delta} of a call out of the money")
        moneyness = int(option_type) * (forward - strike)
        expected = 1.0 if moneyness > 0.0 else 0.5 if moneyness == 0.0 else 0.0
        if not abs(results["cash probability"] - expected) <= tolerance:
            failures.append(
                f"probability of the {option_type.name} {strike}: {results['cash probability']}, expected {expected}"
            )
    assert failures == []


def test_bachelier_vs_black_convergence() -> None:
    forward, strike, relative_vol = 100.0, 100.0, 0.01
    bachelier = BachelierCalculator.from_type_strike(
        _CALL, strike, forward, relative_vol * forward, 1.0
    ).value()
    black = BlackCalculator.from_type_strike(_CALL, strike, forward, relative_vol, 1.0).value()
    assert abs(bachelier - black) / black <= 1e-2
