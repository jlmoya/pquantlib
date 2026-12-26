"""The Monte Carlo engines of the Heston process with a ``HestonSLVProcess``, compared with C++.

Reference: migration-harness/references/java/pricingengines/heston/slv/engines.json
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.asian_option import AverageType, DiscreteAveragingAsianOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.asian.mc_discr_geom_av_price_heston import MakeMCDiscreteGeometricAPHestonEngine
from pquantlib.pricingengines.vanilla.mc_european_heston_engine import MakeMCEuropeanHestonEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.heston_slv_process import HestonSLVProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(16, Month.September, 2015)
_CASES = reference_reader.load("java/pricingengines/heston/slv/engines")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["name"] for case in _CASES])
def test_prices_and_errors_match_cpp(case: dict[str, Any]) -> None:
    dc = Actual365Fixed()
    leverage = FixedLocalVolSurface(
        reference_date=_TODAY,
        times=[0.0, 0.5, 1.0],
        strikes=[60.0, 90.0, 110.0, 160.0],
        local_vol_matrix=np.array([[1.3 - 0.15 * i + 0.05 * j for j in range(3)] for i in range(4)]),
        day_counter=dc,
    )
    heston = HestonProcess(
        risk_free_rate=FlatForward(_TODAY, SimpleQuote(0.05), dc),
        dividend_yield=FlatForward(_TODAY, SimpleQuote(0.02), dc),
        s0=SimpleQuote(100.0),
        v0=0.06,
        kappa=1.5,
        theta=0.05,
        sigma=case["inputs"]["sigma"],
        rho=-0.6,
    )
    process = HestonSLVProcess(heston, leverage, case["inputs"]["mixing"])
    payoff = PlainVanillaPayoff(OptionType.Call, 105.0)
    exercise = EuropeanExercise(_TODAY + 360)
    if case["name"].startswith("European"):
        option = VanillaOption(payoff, exercise)
        option.set_pricing_engine(
            MakeMCEuropeanHestonEngine(process)
            .with_steps(12)
            .with_antithetic_variate()
            .with_samples(300)
            .with_seed(42)
            .engine()
        )
    else:
        fixing_dates = [_TODAY + days for days in (90, 180, 270, 360)]
        option = DiscreteAveragingAsianOption(AverageType.Geometric, 1.0, 0, fixing_dates, payoff, exercise)
        option.set_pricing_engine(
            MakeMCDiscreteGeometricAPHestonEngine(process).with_steps(12).with_samples(300).with_seed(42).engine()
        )
    for calculated, expected in zip((option.npv(), option.error_estimate()), case["expected"], strict=True):
        tolerance.tight(calculated, expected)
