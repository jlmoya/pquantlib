"""Pagoda options by Monte Carlo.

# C++ parity: test-suite/pagodaoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.experimental.exoticoptions.pagoda_option import PagodaOption
from pquantlib.pricingengines.exoticoptions.mc_pagoda_engine import MakeMCPagodaEngine

from ._tools import evaluation_date, four_assets


def test_cached() -> None:
    today = evaluation_date()
    roof = 0.20
    fraction = 0.62
    option = PagodaOption([today + i * 90 for i in range(1, 5)], roof, fraction)
    process = four_assets(today, (0.15, 0.20, 0.35, 0.30))
    seed = 86421
    fixed_samples = 1023

    option.set_pricing_engine(
        MakeMCPagodaEngine(process).with_samples(fixed_samples).with_seed(seed).build()
    )
    value = option.npv()
    assert abs(value - 0.01221094) <= 1.0e-8

    minimum_tol = 1.0e-2
    tolerance = min(option.error_estimate() / 2.0, minimum_tol * value)
    option.set_pricing_engine(
        MakeMCPagodaEngine(process).with_absolute_tolerance(tolerance).with_seed(seed).build()
    )
    option.npv()
    assert option.error_estimate() <= tolerance
