"""AnalyticHestonHullWhiteEngine against C++ over maturities, strikes and mean reversions.

Reference: migration-harness/references/java/pricingengines/vanilla/analytic/heston/hull/white.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_heston_hull_white_engine import (
    AnalyticHestonHullWhiteEngine,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.testing import reference_reader, tolerance
from tests.pricingengines.vanilla._heston_family import TODAY, flat


@pytest.mark.parametrize("quadrature", ["default", "adaptive"])
@pytest.mark.parametrize(
    "case",
    reference_reader.load("java/pricingengines/vanilla/analytic/heston/hull/white")["cases"],
    ids=lambda c: c["name"],
)
def test_prices_match_cpp(case: dict[str, Any], quadrature: str) -> None:
    ObservableSettings().evaluation_date = TODAY
    r, q, s0 = flat(0.0525), flat(0.04), SimpleQuote(100.0)
    heston = HestonModel(
        HestonProcess(
            risk_free_rate=r,
            dividend_yield=q,
            s0=s0,
            v0=0.04,
            kappa=1.0,
            theta=0.04,
            sigma=0.4,
            rho=-0.7,
        )
    )
    inputs = case["inputs"]
    hull_white = HullWhite(r, inputs["a"], inputs["sigma"])
    if quadrature == "default":
        engine = AnalyticHestonHullWhiteEngine(heston, hull_white)
    else:
        engine = AnalyticHestonHullWhiteEngine.with_lobatto(heston, hull_white, 1e-10, 1000000)

    expected = iter(case["expected"][quadrature])
    for years in inputs["years"]:
        maturity = TODAY + years * 365
        forward = s0.value() * q.discount(maturity) / r.discount(maturity)
        for moneyness in inputs["moneyness"]:
            for option_type in (OptionType.Call, OptionType.Put):
                option = VanillaOption(
                    PlainVanillaPayoff(option_type, moneyness * forward), EuropeanExercise(maturity)
                )
                option.set_pricing_engine(engine)
                tolerance.tight(option.npv(), next(expected))
    assert next(expected, None) is None
