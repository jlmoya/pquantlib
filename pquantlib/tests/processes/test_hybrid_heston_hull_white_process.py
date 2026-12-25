"""HybridHestonHullWhiteProcess and the Monte Carlo engine built on it against C++.

Reference: migration-harness/references/java/processes/hybrid/heston/hull/white/process.json
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.mc_heston_hull_white_engine import MakeMCHestonHullWhiteEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.hull_white_forward_process import HullWhiteForwardProcess
from pquantlib.processes.hybrid_heston_hull_white_process import (
    Discretization,
    HybridHestonHullWhiteProcess,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_TODAY = Date.from_ymd(15, Month.July, 2026)
_CASES = {
    c["name"]: c for c in reference_reader.load("java/processes/hybrid/heston/hull/white/process")["cases"]
}


def _curve(level: float) -> InterpolatedZeroCurve:
    return InterpolatedZeroCurve(
        [_TODAY + Period(i, TimeUnit.Years) for i in range(32)],
        [level + 0.0001 * math.exp(math.sin(float(i))) for i in range(32)],
        Actual365Fixed(),
    )


def _process(discretization: Discretization, *, sigma: float = 0.5) -> HybridHestonHullWhiteProcess:
    r = _curve(0.04)
    heston = HestonProcess(
        risk_free_rate=r,
        dividend_yield=_curve(0.02),
        s0=SimpleQuote(100.0),
        v0=0.04,
        kappa=1.5,
        theta=0.06,
        sigma=sigma,
        rho=-0.7,
    )
    hull_white = HullWhiteForwardProcess(r, 0.05, 0.02)
    hull_white.set_forward_measure_time(12.0)
    return HybridHestonHullWhiteProcess(heston, hull_white, 0.4, discretization)


@pytest.mark.parametrize(
    ("name", "discretization"),
    [("euler", Discretization.Euler), ("bsm_hull_white", Discretization.BSMHullWhite)],
)
def test_process_matches_cpp(name: str, discretization: Discretization) -> None:
    ObservableSettings().evaluation_date = _TODAY
    case = _CASES[name]
    dt = case["inputs"]["dt"]
    dw = np.array(case["inputs"]["dw"])
    process = _process(discretization)
    tolerance.tight(process.eta(), case["expected"]["eta"])
    for a, e in zip(process.initial_values(), case["expected"]["initialValues"], strict=True):
        tolerance.tight(a, e)
    for point in case["expected"]["points"]:
        t = point["t"]
        x = np.array(point["x"])
        for a, e in zip(process.drift(t, x), point["drift"], strict=True):
            tolerance.tight(a, e)
        for a, e in zip(process.diffusion(t, x).flat, np.array(point["diffusion"]).flat, strict=True):
            tolerance.tight(a, e)
        for a, e in zip(process.evolve(t, x, dt, dw), point["evolve"], strict=True):
            tolerance.tight(a, e)
        tolerance.tight(process.numeraire(t, x), point["numeraire"])


def test_diffusion_without_volatility_of_volatility() -> None:
    ObservableSettings().evaluation_date = _TODAY
    case = _CASES["diffusion_without_vol_of_vol"]
    m = _process(Discretization.Euler, sigma=0.0).diffusion(
        case["inputs"]["t"], np.array([100.0, 0.04, 0.04])
    )
    assert np.isnan(m).ravel().tolist() == case["expected"]["isNaN"]


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("engine_")])
def test_monte_carlo_engine_matches_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    case = _CASES[name]
    inputs = case["inputs"]
    exercise = EuropeanExercise(_TODAY + Period(5, TimeUnit.Years))
    process = _process(Discretization.BSMHullWhite)
    # The hybrid process keeps the time that it was built with; only its Hull-White process gets the new one.
    process.hull_white_process().set_forward_measure_time(
        Actual365Fixed().year_fraction(_TODAY, exercise.last_date())
    )
    maker = (
        MakeMCHestonHullWhiteEngine(process)
        .with_steps(4)
        .with_antithetic_variate(inputs["antithetic"])
        .with_control_variate(inputs["controlVariate"])
        .with_seed(42)
    )
    if "samples" in inputs:
        maker = maker.with_samples(inputs["samples"])
    else:
        maker = maker.with_absolute_tolerance(inputs["tolerance"])
    option = VanillaOption(PlainVanillaPayoff(OptionType.Put, 95.0), exercise)
    option.set_pricing_engine(maker.engine())
    tolerance.tight(option.npv(), case["expected"]["npv"])
    tolerance.tight(option.error_estimate(), case["expected"]["errorEstimate"])
