"""The samples that calculate for longer print what the examples of C++ print, line by line.

References: ``migration-harness/cpp/probes/java/samples/longer_examples_probe.cpp``, which runs the sources of the examples
of QuantLib v1.44.1. Lines with the time that something took are left out.

In GlobalOptimizer the results of the firefly algorithm, and those of the particle swarm in 30 dimensions, change from run to
run of the C++ program, which takes a seed from the clock. The probe gives a seed to the fireflies and optimizes in 3 and 10
dimensions only; in 30 the differential evolution would take minutes in Python as well.

FittedBondCurve starts from the date of today; the probe and the test let it start from 16 September 2015.

BasketLosses and LatentModel simulate 100000 times, which takes minutes in Python. The probe runs these examples with the
smaller number of simulations that is among the inputs of its cases. MarketModels takes hours with the paths of C++; its cases
name the smaller numbers of paths too. The second one is a function of the example that its main program does not call.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib_samples import (
    basket_losses,
    cds,
    fitted_bond_curve,
    gaussian1d_models,
    global_optimizer,
    latent_models,
    market_models,
    multicurve_bootstrapping,
)

_CASES: Final[dict[str, Any]] = {case["name"]: case for case in load("java/samples/longer/examples")["cases"]}


@pytest.fixture(autouse=True)
def _own_market() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """The examples set the evaluation date, and may store fixings."""
    settings = ObservableSettings()
    before = settings.evaluation_date
    IndexManager().clear_histories()
    yield
    IndexManager().clear_histories()
    settings.evaluation_date = before


def _printed(sample: Callable[[], None], capsys: pytest.CaptureFixture[str]) -> list[str]:
    capsys.readouterr()
    sample()
    return [line for line in capsys.readouterr().out.splitlines() if not line.startswith(" time to ")]


def _fitted_bond_curve() -> None:
    fitted_bond_curve.run(Date.from_ymd(16, Month.September, 2015))


@pytest.mark.parametrize(
    ("example", "sample"),
    [
        ("CDS", cds.run),
        ("FittedBondCurve", _fitted_bond_curve),
        ("Gaussian1dModels", gaussian1d_models.run),
        ("MulticurveBootstrapping", multicurve_bootstrapping.run),
    ],
)
def test_lines(example: str, sample: Callable[[], None], capsys: pytest.CaptureFixture[str]) -> None:
    assert _printed(sample, capsys) == _CASES[example]["expected"]


def test_fewer_dimensions(capsys: pytest.CaptureFixture[str]) -> None:
    case = _CASES["GlobalOptimizer"]
    dimensions, seed = case["inputs"]["dimensions"], case["inputs"]["seed of the fireflies"]
    assert _printed(lambda: global_optimizer.run(dimensions, seed), capsys) == case["expected"]
    assert global_optimizer.run.__defaults__ == ((3, 10, 30), None)


def test_infinite_coordinate() -> None:
    expected = _CASES["GlobalOptimizer, infinite coordinate"]["expected"]
    x = np.array([math.inf, 0.0])
    assert math.isnan(global_optimizer.ackley(x)) == expected["ackley"]
    assert math.isnan(global_optimizer.ackley_values(x)[0]) == expected["ackleyValues"]
    assert math.isnan(global_optimizer.eggholder(x)) == expected["eggholder"]


@pytest.mark.parametrize(
    ("example", "sample"), [("BasketLosses", basket_losses.run), ("LatentModel", latent_models.run)]
)
def test_fewer_simulations(
    example: str, sample: Callable[[int], None], capsys: pytest.CaptureFixture[str]
) -> None:
    case = _CASES[example]
    simulations = case["inputs"]["simulations"]
    assert _printed(lambda: sample(simulations), capsys) == case["expected"]


@pytest.mark.parametrize("sample", [basket_losses, latent_models])
def test_the_default_is_the_number_of_simulations_of_the_example(sample: Any) -> None:
    assert sample.SIMULATIONS == 100000
    assert sample.run.__defaults__ == (sample.SIMULATIONS,)


def test_fewer_paths_of_the_inverse_floater(capsys: pytest.CaptureFixture[str]) -> None:
    case = _CASES["MarketModels"]
    paths = market_models.Paths(**case["inputs"])
    assert _printed(lambda: market_models.run(paths), capsys) == case["expected"]


def test_fewer_paths_of_the_bermudan_swaption(capsys: pytest.CaptureFixture[str]) -> None:
    case = _CASES["MarketModels, Bermudan"]
    paths = market_models.Paths(**case["inputs"])
    assert _printed(lambda: market_models.bermudan(paths), capsys) == case["expected"]


def test_the_default_is_the_number_of_paths_of_the_example() -> None:
    floater = market_models.Paths(training=65536, pricing=65536, vegas=16384, outer=256, inner=255)
    bermudan = market_models.Paths(training=65536, pricing=16384, vegas=1048576, outer=256, inner=255)
    assert market_models.run.__defaults__ == (floater,)
    assert market_models.inverse_floater.__defaults__ == (floater,)
    assert market_models.bermudan.__defaults__ == (bermudan,)
