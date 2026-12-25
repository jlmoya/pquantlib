"""MCEuropeanHestonEngine for the schemes of the Heston process against C++.

Reference: migration-harness/references/java/pricingengines/vanilla/mc/european/heston.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy, PseudoRandom
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.mc_european_heston_engine import MakeMCEuropeanHestonEngine
from pquantlib.processes.heston_process import Discretization, HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.testing import reference_reader, tolerance
from tests.pricingengines.vanilla._heston_family import TODAY, flat


@pytest.mark.parametrize(
    "case",
    reference_reader.load("java/pricingengines/vanilla/mc/european/heston")["cases"],
    ids=lambda c: c["name"],
)
def test_price_and_error_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = TODAY
    inputs = case["inputs"]
    process = HestonProcess(
        risk_free_rate=flat(0.05),
        dividend_yield=flat(0.02),
        s0=SimpleQuote(100.0),
        v0=0.04,
        kappa=1.2,
        theta=0.06,
        sigma=0.5,
        rho=-0.6,
        discretization=Discretization[inputs["scheme"]],
    )
    rng = LowDiscrepancy if inputs["low_discrepancy"] else PseudoRandom
    maker = (
        MakeMCEuropeanHestonEngine(process, rng_traits=rng)
        .with_steps(inputs["steps"])
        .with_samples(inputs["samples"])
    )
    if not inputs["low_discrepancy"]:
        maker = maker.with_antithetic_variate().with_seed(1234)
    option = VanillaOption(PlainVanillaPayoff(OptionType.Call, 95.0), EuropeanExercise(TODAY + 365))
    option.set_pricing_engine(maker.engine())
    tolerance.tight(option.npv(), case["expected"]["npv"])
    if "error" in case["expected"]:
        tolerance.tight(option.error_estimate(), case["expected"]["error"])
