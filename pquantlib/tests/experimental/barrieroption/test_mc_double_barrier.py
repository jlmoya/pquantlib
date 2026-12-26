"""The Monte Carlo engine for double barriers with either kind of random numbers, compared with C++.

Reference: migration-harness/references/java/experimental/barrieroption/mc/double/barrier.json
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.barrieroption.mc_double_barrier_engine import MakeMCDoubleBarrierEngine
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.math.randomnumbers.inverse_cumulative_rsg import InverseCumulativeRsg
from pquantlib.math.randomnumbers.random_number_generator import InverseCumulative, UniformSequenceGenerator
from pquantlib.math.randomnumbers.rng_traits import LowDiscrepancy, PseudoRandom
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check, outcome

_EXPECTED: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/experimental/barrieroption/mc/double/barrier")["cases"]
}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_DC: Final = Actual365Fixed()
_KIND: Final = {"in": DoubleBarrierType.KnockIn, "out": DoubleBarrierType.KnockOut, "in and out": DoubleBarrierType.KIKO}


def _process(spot: float = 100.0) -> GeneralizedBlackScholesProcess:
    return GeneralizedBlackScholesProcess(
        x0=SimpleQuote(spot),
        dividend_ts=FlatForward.from_rate(_TODAY, 0.02, _DC),
        risk_free_ts=FlatForward.from_rate(_TODAY, 0.05, _DC),
        black_vol_ts=BlackConstantVol(reference_date=_TODAY, calendar=TARGET(), volatility=0.2, day_counter=_DC),
    )


def _pseudo() -> MakeMCDoubleBarrierEngine:
    return MakeMCDoubleBarrierEngine(_process())


def _low(spot: float = 100.0) -> MakeMCDoubleBarrierEngine:
    return MakeMCDoubleBarrierEngine(_process(spot), LowDiscrepancy)


def _results(engine: Callable[[], PricingEngine], kind: str = "out") -> dict[str, object]:
    ObservableSettings().evaluation_date = _TODAY
    option = DoubleBarrierOption(
        _KIND[kind],
        85.0,
        115.0,
        3.0,
        PlainVanillaPayoff(OptionType.Call, 98.0),
        EuropeanExercise(_TODAY + 180),
    )

    def value() -> float:
        option.set_pricing_engine(engine())
        return option.npv()

    return {"value": outcome(value), "error estimate": outcome(option.error_estimate)}


@pytest.mark.parametrize("kind", ["out", "in"])
def test_values(kind: str) -> None:
    makers = {
        "pseudo": _pseudo().with_steps(8).with_seed(42),
        "low discrepancy": _low().with_steps(8).with_seed(42),
        "low discrepancy, bridge": _low().with_steps_per_year(20).with_seed(42).with_brownian_bridge(),
        "low discrepancy, antithetic": _low().with_steps(8).with_antithetic_variate(),
    }
    for name, maker in makers.items():
        case = f"{name}, in" if kind == "in" else name
        check(_results(maker.with_samples(255).build, kind), _EXPECTED[case], case)


def test_samples_and_tolerance() -> None:
    makers = {
        "one sample": _pseudo().with_steps(8).with_samples(1),
        "one sample, low discrepancy": _low().with_steps(8).with_samples(1),
        "tolerance": _pseudo().with_steps(4).with_absolute_tolerance(0.05),
        "tolerance, few samples": _pseudo().with_steps(4).with_absolute_tolerance(0.01).with_max_samples(1500),
        "no samples": _low().with_steps(4),
    }
    for name, maker in makers.items():
        check(_results(maker.with_seed(42).build), _EXPECTED[name], name)


def test_refusals() -> None:
    engines: dict[str, Callable[[], PricingEngine]] = {
        "tolerance, low discrepancy": lambda: _low().with_steps(4).with_absolute_tolerance(0.05).build(),
        "tolerance and samples": lambda: _pseudo().with_absolute_tolerance(0.05).with_samples(10).build(),
        "samples and tolerance": lambda: _low().with_samples(10).with_absolute_tolerance(0.05).build(),
        "no steps": lambda: _low().with_samples(10).build(),
        "steps twice": lambda: _low().with_steps(4).with_steps_per_year(4).with_samples(10).build(),
        "zero steps": lambda: _low().with_steps(0).with_samples(10).build(),
        "zero steps per year": lambda: _low().with_steps_per_year(0).with_samples(10).build(),
        "barrier touched": lambda: _low(115.0).with_steps(4).with_samples(10).build(),
        "no underlying": lambda: _low(0.0).with_steps(4).with_samples(10).build(),
        "in and out": lambda: _low().with_steps(4).with_samples(10).build(),
    }
    for name, engine in engines.items():
        kind = "in and out" if name == "in and out" else "out"
        check(_results(engine, kind), _EXPECTED[name], name)


def test_the_seed_goes_to_the_generator_as_it_is() -> None:
    seeds: list[int] = []

    class Recorded(PseudoRandom):
        @classmethod
        def make_sequence_generator(
            cls, dimension: int, seed: int
        ) -> InverseCumulativeRsg[UniformSequenceGenerator, InverseCumulative]:
            seeds.append(seed)
            return super().make_sequence_generator(dimension, seed)

    _results(MakeMCDoubleBarrierEngine(_process(), Recorded).with_steps(4).with_samples(10).build)
    assert seeds == [0]
