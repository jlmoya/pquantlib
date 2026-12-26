"""Himalaya options by Monte Carlo.

# C++ parity: test-suite/himalayaoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.experimental.exoticoptions.himalaya_option import HimalayaOption
from pquantlib.pricingengines.exoticoptions.mc_himalaya_engine import MakeMCHimalayaEngine

from ._tools import evaluation_date, four_assets


def test_cached() -> None:
    today = evaluation_date()
    strike = 101.0
    option = HimalayaOption([today + i * 90 for i in range(5)], strike)
    process = four_assets(today, (100.0, 110.0, 90.0, 105.0))
    seed = 86421
    fixed_samples = 1023

    option.set_pricing_engine(
        MakeMCHimalayaEngine(process).with_samples(fixed_samples).with_seed(seed).build()
    )
    value = option.npv()
    assert abs(value - 5.93632056) <= 1.0e-8

    minimum_tol = 1.0e-2
    tolerance = min(option.error_estimate() / 2.0, minimum_tol * value)
    option.set_pricing_engine(
        MakeMCHimalayaEngine(process).with_absolute_tolerance(tolerance).with_seed(seed).build()
    )
    option.npv()
    assert option.error_estimate() <= tolerance
