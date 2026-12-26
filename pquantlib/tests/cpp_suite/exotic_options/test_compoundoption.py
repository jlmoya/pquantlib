"""Options on options.

# C++ parity: test-suite/compoundoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.compound_option import CompoundOption
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.exotic.analytic_compound_option_engine import AnalyticCompoundOptionEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine

from ..utilities import time_to_days
from ._tools import Checks, Market, evaluation_date


def test_put_call_parity() -> None:
    # Test Put Call Parity for compound options.
    # Formula taken from: "Foreign Exchange Risk", Wystup, Risk 2002
    # Page 81, Equation 9.5
    values = [
        # type Mother, typeDaughter, strike Mother, strike Daughter,  spot,    q,    r,    t Mother, t Daughter,  vol
        (OptionType.Put, OptionType.Call, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35),
        (OptionType.Call, OptionType.Call, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35),
        (OptionType.Call, OptionType.Put, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35),
        (OptionType.Call, OptionType.Call, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11),
        (OptionType.Call, OptionType.Put, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11),
        (OptionType.Call, OptionType.Call, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22),
        (OptionType.Call, OptionType.Put, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22),
        (OptionType.Call, OptionType.Call, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08),
        (OptionType.Call, OptionType.Put, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08),
        (OptionType.Call, OptionType.Call, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17),
        (OptionType.Call, OptionType.Put, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17),
    ]
    today = evaluation_date()
    market = Market(Actual360())
    checks = Checks()
    for _type_mother, type_daughter, strike_mother, strike_daughter, s, q, r, t_mother, t_daughter, v in values:
        payoff_daughter = PlainVanillaPayoff(type_daughter, strike_daughter)
        mother_date = today + time_to_days(t_mother)
        exercise_mother = EuropeanExercise(mother_date)
        exercise_daughter = EuropeanExercise(today + time_to_days(t_daughter))
        market.set(s, q, r, v)

        call = CompoundOption(
            PlainVanillaPayoff(OptionType.Call, strike_mother), exercise_mother, payoff_daughter, exercise_daughter
        )
        put = CompoundOption(
            PlainVanillaPayoff(OptionType.Put, strike_mother), exercise_mother, payoff_daughter, exercise_daughter
        )
        vanilla = EuropeanOption(payoff_daughter, exercise_daughter)
        compound_engine = AnalyticCompoundOptionEngine(market.process)
        call.set_pricing_engine(compound_engine)
        put.set_pricing_engine(compound_engine)
        vanilla.set_pricing_engine(AnalyticEuropeanEngine(market.process))

        discounted_strike = strike_mother * market.risk_free_curve.discount(mother_date)
        calculated = call.npv() + discounted_strike - put.npv() - vanilla.npv()
        checks.close(calculated, 0.0, 1.0e-8, type_daughter.name, strike_mother, strike_daughter, s)
    checks.done()


def test_values() -> None:
    values = [
        # type Mother, typeDaughter, strike Mother, strike Daughter,  spot,    q,    r,    t Mother, t Daughter,  vol,   value,    tol, delta, gamma, vega, theta
        # Tolerance is taken to be pretty high with 1.0e-3, since the price/theta is very sensitive with respect to
        # the implementation of the bivariate normal - which differs in the various implementations.
        # Option Value Taken from Haug 2007, Greeks from www.sitmo.com
        (OptionType.Put, OptionType.Call, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35, 21.1965, 1.0e-3, -0.1966, 0.0007, -32.1241, -3.3837),
        # *********************************************************
        # Option Values and Greeks taken from www.sitmo.com
        (OptionType.Call, OptionType.Call, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35, 17.5945, 1.0e-3, 0.3219, 0.0038, 106.5185, -65.1614),
        (OptionType.Call, OptionType.Put, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35, 18.7128, 1.0e-3, -0.2906, 0.0036, 103.3856, -46.6982),
        (OptionType.Put, OptionType.Put, 50.0, 520.0, 500.0, 0.03, 0.08, 0.25, 0.5, 0.35, 15.2601, 1.0e-3, 0.1760, 0.0005, -35.2570, -10.1126),
        # type Mother, typeDaughter, strike Mother, strike Daughter,  spot,    q,    r,    t Mother, t Daughter,  vol,   value,    tol, delta, gamma, vega, theta
        (OptionType.Call, OptionType.Call, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11, 0.0729, 1.0e-3, 0.6614, 2.5762, 0.5812, -0.0297),
        (OptionType.Call, OptionType.Put, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11, 0.0074, 1.0e-3, -0.1334, 1.9681, 0.2933, -0.0155),
        (OptionType.Put, OptionType.Call, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11, 0.0021, 1.0e-3, -0.0426, 0.7252, -0.0052, -0.0058),
        (OptionType.Put, OptionType.Put, 0.05, 1.14, 1.20, 0.0, 0.01, 0.5, 2.0, 0.11, 0.0192, 1.0e-3, 0.1626, 0.1171, -0.2931, -0.0028),
        # type Mother, typeDaughter, strike Mother, strike Daughter,  spot,    q,    r,    t Mother, t Daughter,  vol,   value,    tol, delta, gamma, vega, theta
        (OptionType.Call, OptionType.Call, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22, 0.4419, 1.0e-3, 0.1049, 0.0195, 11.3368, -6.2871),
        (OptionType.Call, OptionType.Put, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22, 2.6112, 1.0e-3, -0.3618, 0.0337, 28.4843, -13.4124),
        (OptionType.Put, OptionType.Call, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22, 4.1616, 1.0e-3, -0.3174, 0.0024, -26.6403, -2.2720),
        (OptionType.Put, OptionType.Put, 10.0, 122.0, 120.0, 0.06, 0.02, 0.1, 0.7, 0.22, 1.0914, 1.0e-3, 0.1748, 0.0165, -9.4928, -4.8995),
        # *********************************************************
        # *********************************************************
        # Option Values and Greeks taken from mathfinance VBA implementation
        # type Mother, typeDaughter, strike Mother, strike Daughter,  spot,    q,    r,    t Mother, t Daughter,  vol,   value,    tol, delta, gamma, vega, theta
        (OptionType.Call, OptionType.Call, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08, 0.0099, 1.0e-3, 0.0285, 0.0688, 0.7764, -0.0027),
        (OptionType.Call, OptionType.Put, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08, 0.9826, 1.0e-3, -0.7224, 0.2158, 2.7279, -0.3332),
        (OptionType.Put, OptionType.Call, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08, 0.3585, 1.0e-3, -0.0720, -0.0835, -1.5633, -0.0117),
        (OptionType.Put, OptionType.Put, 0.4, 8.2, 8.0, 0.05, 0.00, 2.0, 3.0, 0.08, 0.0168, 1.0e-3, 0.0378, 0.0635, 0.3882, 0.0021),
        # type Mother, typeDaughter, strike Mother, strike Daughter,  spot,    q,    r,    t Mother, t Daughter,  vol,   value,    tol, delta, gamma, vega, theta
        (OptionType.Call, OptionType.Call, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17, 0.0680, 1.0e-3, 0.4937, 2.1271, 0.4418, -0.0843),
        (OptionType.Call, OptionType.Put, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17, 0.0605, 1.0e-3, -0.4169, 2.0836, 0.4330, -0.0697),
        (OptionType.Put, OptionType.Call, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17, 0.0081, 1.0e-3, -0.0417, 0.0761, -0.0045, -0.0020),
        (OptionType.Put, OptionType.Put, 0.02, 1.6, 1.6, 0.013, 0.022, 0.45, 0.5, 0.17, 0.0078, 1.0e-3, 0.0413, 0.0326, -0.0133, -0.0016),
    ]
    today = evaluation_date()
    market = Market(Actual360())
    checks = Checks()
    for (
        type_mother, type_daughter, strike_mother, strike_daughter, s, q, r, t_mother, t_daughter, v,
        npv, tol, delta, gamma, vega, theta,
    ) in values:  # fmt: skip
        market.set(s, q, r, v)
        option = CompoundOption(
            PlainVanillaPayoff(type_mother, strike_mother),
            EuropeanExercise(today + time_to_days(t_mother)),
            PlainVanillaPayoff(type_daughter, strike_daughter),
            EuropeanExercise(today + time_to_days(t_daughter)),
        )
        option.set_pricing_engine(AnalyticCompoundOptionEngine(market.process))
        for name, calculated, expected in (
            ("value", option.npv(), npv),
            ("delta", option.delta(), delta),
            ("gamma", option.gamma(), gamma),
            ("vega", option.vega(), vega),
            ("theta", option.theta(), theta),
        ):
            checks.close(calculated, expected, tol, name, type_mother.name, type_daughter.name, strike_mother, s)
    checks.done()
