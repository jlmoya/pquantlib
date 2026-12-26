"""Binomial engines on the trees with time-dependent parameters against the analytic values.

# C++ parity: test-suite/extendedtrees.cpp (v1.44.1).
"""

from __future__ import annotations

import itertools

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from tests.cpp_suite.utilities import flat_rate, flat_vol, relative_error


def _check_engine_consistency(tree: TreeBuilder, steps: int, value_tolerance: float) -> None:
    """``testEngineConsistency``."""
    tolerance = {"value": value_tolerance, "delta": 1.0e-3, "gamma": 1.0e-4, "theta": 0.03}
    day_counter = Actual360()
    today = ObservableSettings().evaluation_date_or_today()
    spot, vol, q_rate, r_rate = (SimpleQuote(0.0) for _ in range(4))
    process = BlackScholesMertonProcess(
        x0=spot,
        dividend_ts=flat_rate(q_rate, day_counter, today),
        risk_free_ts=flat_rate(r_rate, day_counter, today),
        black_vol_ts=flat_vol(vol, day_counter, today),
    )
    failures: list[str] = []
    for option_type, strike, length in itertools.product(
        (OptionType.Call, OptionType.Put), (75.0, 100.0, 125.0), (1,)
    ):
        exercise = EuropeanExercise(today + length * 360)
        payoff = PlainVanillaPayoff(option_type, strike)
        reference = EuropeanOption(payoff, exercise)
        reference.set_pricing_engine(AnalyticEuropeanEngine(process))
        option = EuropeanOption(payoff, exercise)
        option.set_pricing_engine(BinomialVanillaEngine(process, steps, tree))
        for u, q, r, v in itertools.product((100.0,), (0.00, 0.05), (0.01, 0.05, 0.15), (0.11, 0.50, 1.20)):
            spot.set_value(u)
            q_rate.set_value(q)
            r_rate.set_value(r)
            vol.set_value(v)
            expected = {"value": reference.npv()}
            calculated = {"value": option.npv()}
            if option.npv() > spot.value() * 1.0e-5:
                expected |= {
                    "delta": reference.delta(),
                    "gamma": reference.gamma(),
                    "theta": reference.theta(),
                }
                calculated |= {"delta": option.delta(), "gamma": option.gamma(), "theta": option.theta()}
            failures += [
                f"{greek} of {option_type.name} {strike}, q {q}, r {r}, vol {v}: "
                f"{value}, expected {expected[greek]}"
                for greek, value in calculated.items()
                if not relative_error(expected[greek], value, u) <= tolerance[greek]
            ]
    assert failures == []


def test_jr_binomial_engines() -> None:
    _check_engine_consistency(TreeBuilder.ExtendedJarrowRudd, 251, 0.002)


def test_crr_binomial_engines() -> None:
    _check_engine_consistency(TreeBuilder.ExtendedCoxRossRubinstein, 501, 0.02)


def test_eqp_binomial_engines() -> None:
    _check_engine_consistency(TreeBuilder.ExtendedAdditiveEQPBinomialTree, 501, 0.02)


def test_tgeo_binomial_engines() -> None:
    _check_engine_consistency(TreeBuilder.ExtendedTrigeorgis, 251, 0.002)


def test_tian_binomial_engines() -> None:
    _check_engine_consistency(TreeBuilder.ExtendedTian, 251, 0.002)


def test_lr_binomial_engines() -> None:
    _check_engine_consistency(TreeBuilder.ExtendedLeisenReimer, 251, 1.0e-6)


def test_joshi_binomial_engines() -> None:
    _check_engine_consistency(TreeBuilder.ExtendedJoshi4, 251, 1.0e-7)
