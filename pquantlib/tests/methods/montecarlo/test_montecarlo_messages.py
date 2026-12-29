"""Refusals of the Monte Carlo classes, degenerate bridges and a calibration without paths, against C++."""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.methods.finitedifferences.tridiagonal_operator import TridiagonalOperator
from pquantlib.methods.finitedifferences.utilities.smile_section_rnd_calculator import (
    SmileSectionRNDCalculator,
)
from pquantlib.methods.montecarlo.brownian_bridge import BrownianBridge
from pquantlib.methods.montecarlo.gaussian_sequence_generator import make_pseudo_random_rsg
from pquantlib.methods.montecarlo.longstaff_schwartz_path_pricer import LongstaffSchwartzPathPricer
from pquantlib.methods.montecarlo.lsm_basis_system import LsmBasisSystem, PolynomialType
from pquantlib.methods.montecarlo.multi_path import MultiPath
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.methods.montecarlo.path import Path
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.mc_american_engine import AmericanPathPricer
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid
from tests.outcomes import check, outcome

_CASES: Final[list[dict[str, Any]]] = load("java/methods/montecarlo/montecarlo/messages")["cases"]
_EXPECTED: Final[dict[str, Any]] = {c["name"]: c["expected"] for c in _CASES}
_BRIDGES: Final = [c for c in _CASES if c["name"] == "brownian bridge"]


def _grid() -> TimeGrid:
    return TimeGrid.regular(1.0, 4)


@pytest.mark.parametrize("case", _BRIDGES, ids=lambda c: str(c["inputs"]["times"]))
def test_brownian_bridge(case: dict[str, Any]) -> None:
    """Repeated times and times out of order give NaN and infinity."""
    bridge = BrownianBridge.from_times(case["inputs"]["times"])
    actual = {
        "left": bridge.left_weight(),
        "right": bridge.right_weight(),
        "deviation": bridge.std_deviation(),
        "path": bridge.transform(np.asarray(case["inputs"]["variates"], dtype=np.float64)),
    }
    check(actual, case["expected"])


def test_messages() -> None:
    process = OrnsteinUhlenbeckProcess(speed=0.1, vol=0.2)
    two = StochasticProcessArray([process, process], np.array([[1.0, 0.5], [0.5, 1.0]]))
    grid = _grid()
    actual = {
        "bridge": outcome(lambda: BrownianBridge(4).transform(np.full(3, 0.1))),
        "assets": outcome(lambda: MultiPath.from_assets_and_grid(0, grid)),
        "path": outcome(lambda: Path(grid, np.zeros(3))),
        "generator, length": outcome(lambda: PathGenerator(process, 1.0, 4, make_pseudo_random_rsg(3, 42))),
        "generator, grid": outcome(
            lambda: PathGenerator.with_time_grid(process, grid, make_pseudo_random_rsg(3, 42))
        ),
        "several assets": outcome(lambda: MultiPathGenerator(two, grid, make_pseudo_random_rsg(7, 42))),
        "several assets, bridge": outcome(
            lambda: MultiPathGenerator(two, grid, make_pseudo_random_rsg(8, 42), True).next()
        ),
        "basis": outcome(lambda: LsmBasisSystem.multi_path_basis_system(0, 2, PolynomialType.Monomial)),
    }
    expected = dict(_EXPECTED["messages"])
    assert expected.pop("dimension") == "none"
    assert make_pseudo_random_rsg(0, 42).dimension() == 0
    assert actual.keys() == expected.keys()
    check(actual, expected)


def test_seed_from_the_clock() -> None:
    """With a seed of 0 each generator has numbers of its own."""
    draws = [make_pseudo_random_rsg(5, 0).next_sequence().value for _ in range(2)]
    assert np.all(np.isfinite(np.stack(draws)))
    assert not np.array_equal(draws[0], draws[1])


def test_tridiagonal_operator_messages() -> None:
    pair, triple = np.ones(2), np.ones(3)
    op = TridiagonalOperator(low=pair, mid=triple, high=pair)
    singular = TridiagonalOperator(low=pair, mid=np.zeros(3), high=pair)
    empty = TridiagonalOperator(0)
    actual = [
        outcome(lambda: TridiagonalOperator(1)),
        outcome(lambda: TridiagonalOperator(low=np.ones(1), mid=triple, high=pair)),
        outcome(lambda: TridiagonalOperator(low=pair, mid=triple, high=np.ones(1))),
        outcome(lambda: empty.apply_to(pair)),
        outcome(lambda: op.apply_to(pair)),
        outcome(lambda: empty.solve_for(pair)),
        outcome(lambda: op.solve_for(pair)),
        outcome(lambda: singular.solve_for(triple)),
        outcome(lambda: op.solve_for(triple)),
        outcome(lambda: empty.sor(pair, 1e-8)),
        outcome(lambda: op.sor(pair, 1e-8)),
        outcome(lambda: op.set_mid_row(0, 1.0, 1.0, 1.0)),
        outcome(lambda: op.set_mid_row(2, 1.0, 1.0, 1.0)),
    ]
    check(actual, _EXPECTED["tridiagonal operator"])


def test_smile_section_messages() -> None:
    smile = FlatSmileSection(exercise_time=1.0, volatility=0.2, day_counter=Actual365Fixed())
    actual = [
        outcome(lambda: SmileSectionRNDCalculator(smile, 3, 5.0)),
        outcome(lambda: SmileSectionRNDCalculator(smile, 100, -1.5)),
        outcome(lambda: SmileSectionRNDCalculator(smile).invcdf(0.5)),
        outcome(lambda: SmileSectionRNDCalculator(smile).invcdf(0.5, 1.25)),
    ]
    check(actual, _EXPECTED["smile section"])


def test_calibration_without_paths() -> None:
    payoff = PlainVanillaPayoff(OptionType.Put, 1.0)
    grid = _grid()
    curve = FlatForward(Date.from_ymd(16, Month.September, 2015), SimpleQuote(0.05), Actual365Fixed())
    pricer = LongstaffSchwartzPathPricer(grid, AmericanPathPricer(payoff, 2, PolynomialType.Monomial), curve)
    pricer.calibrate()
    paths = [[1.0, 0.9, 0.8, 0.85, 0.7], [1.0, 1.1, 1.2, 1.1, 1.3], [1.0, 1.1, 1.2, 1.1, 0.5]]
    prices = [pricer(Path(grid, np.array(path))) for path in paths]
    actual = {"prices": prices, "probability": pricer.exercise_probability()}
    check(actual, _EXPECTED["calibration without paths"])
