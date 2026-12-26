"""Everest options by Monte Carlo.

# C++ parity: test-suite/everestoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.exoticoptions.everest_option import EverestOption
from pquantlib.pricingengines.exoticoptions.mc_everest_engine import MakeMCEverestEngine

from ._tools import evaluation_date, four_assets


def test_cached() -> None:
    today = evaluation_date()
    notional = 1.0
    guarantee = 0.0
    option = EverestOption(notional, guarantee, EuropeanExercise(today + 360))
    process = four_assets(today, (1.0, 1.0, 1.0, 1.0))
    seed = 86421
    fixed_samples = 1023

    option.set_pricing_engine(
        MakeMCEverestEngine(process).with_steps_per_year(1).with_samples(fixed_samples).with_seed(seed).build()
    )
    value = option.npv()
    assert abs(value - 0.75784944) <= 1.0e-8

    minimum_tol = 1.0e-2
    tolerance = min(option.error_estimate() / 2.0, minimum_tol * value)
    option.set_pricing_engine(
        MakeMCEverestEngine(process).with_steps_per_year(1).with_absolute_tolerance(tolerance).with_seed(seed).build()
    )
    option.npv()
    assert option.error_estimate() <= tolerance
