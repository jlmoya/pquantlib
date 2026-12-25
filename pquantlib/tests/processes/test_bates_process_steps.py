"""One step and a Monte Carlo price of BatesProcess against C++.

Reference: migration-harness/references/v143/processes/bates.json
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.mc_european_heston_engine import MakeMCEuropeanHestonEngine
from pquantlib.processes.bates_process import BatesProcess
from pquantlib.processes.heston_process import Discretization
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.January, 2026)
_DATES = [_TODAY, _TODAY + 365, _TODAY + 1095]


@pytest.mark.parametrize(
    "case", reference_reader.load("v143/processes/bates")["cases"], ids=lambda c: c["scheme"]
)
def test_steps_and_price_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    scheme = case["scheme"]
    process = BatesProcess(
        risk_free_rate=InterpolatedZeroCurve(_DATES, [0.02, 0.04, 0.05], Actual365Fixed()),
        dividend_yield=InterpolatedZeroCurve(_DATES, [0.01, 0.02, 0.01], Actual365Fixed()),
        s0=SimpleQuote(100.0),
        v0=0.04,
        kappa=1.2,
        theta=0.05,
        sigma=0.3,
        rho=-0.6,
        lambda_=0.8,
        nu=-0.1,
        delta=0.15,
        **({} if scheme == "default" else {"discretization": Discretization[scheme]}),
    )
    assert process.factors() == case["factors"]
    for step in case["steps"]:
        x = process.evolve(0.3, np.array([95.0, 0.04]), 0.25, np.array(step["dw"]))
        for a, e in zip(x, step["x"], strict=True):
            tolerance.tight(a, e)

    exact = process.factors() == 5
    option = VanillaOption(PlainVanillaPayoff(OptionType.Call, 95.0), EuropeanExercise(_TODAY + 365))
    option.set_pricing_engine(
        MakeMCEuropeanHestonEngine(process)
        .with_steps(1 if exact else 4)
        .with_antithetic_variate()
        .with_samples(31 if exact else 127)
        .with_seed(1234)
        .engine()
    )
    tolerance.tight(option.npv(), case["npv"])
    tolerance.tight(option.error_estimate(), case["error"])
