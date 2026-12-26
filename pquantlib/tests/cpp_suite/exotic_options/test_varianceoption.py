"""Variance options in the Heston model.

# C++ parity: test-suite/varianceoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.experimental.varianceoption.variance_option import VarianceOption
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.integral_heston_variance_option_engine import (
    IntegralHestonVarianceOptionEngine,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote

from ..utilities import flat_rate
from ._tools import Checks, evaluation_date


def test_integral_heston() -> None:
    today = evaluation_date()
    s0 = SimpleQuote(1.0)
    risk_free_curve = flat_rate(0.0, Actual360(), today)
    theta = 0.01
    sigma = 0.1
    rho = -0.5
    nominal = 1.0
    checks = Checks()
    for v0, kappa, option_type, strike, t, expected in (
        (2.0, 2.0, OptionType.Call, 0.05, 1.5, 0.9104619),
        (1.5, 2.0, OptionType.Put, 0.7, 1.0, 0.0466796),
    ):
        process = HestonProcess(
            risk_free_rate=risk_free_curve,
            dividend_yield=None,
            s0=s0,
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
        )
        option = VarianceOption(PlainVanillaPayoff(option_type, strike), nominal, today, today + int(360 * t))
        option.set_pricing_engine(IntegralHestonVarianceOptionEngine(process))
        checks.close(option.npv(), expected, 1.0e-7, option_type.name, strike)
    checks.done()
