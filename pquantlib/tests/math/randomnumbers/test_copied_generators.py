"""Every class that is given a generator keeps a copy of it, as the values of C++.

Reference: ``migration-harness/cpp/probes/java/math/randomnumbers/copied_generators_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.experimental.math.clayton_copula_rng import ClaytonCopulaRng
from pquantlib.experimental.math.farlie_gumbel_morgenstern_copula_rng import FarlieGumbelMorgensternCopulaRng
from pquantlib.experimental.math.frank_copula_rng import FrankCopulaRng
from pquantlib.experimental.math.polar_student_t_rng import PolarStudentTRng
from pquantlib.math.randomnumbers.box_muller_gaussian import BoxMullerGaussianRng
from pquantlib.math.randomnumbers.central_limit_gaussian_rng import CLGaussianRng
from pquantlib.math.randomnumbers.inverse_cumulative_rng import InverseCumulativeRng
from pquantlib.math.randomnumbers.inverse_cumulative_rsg import InverseCumulativeRsg
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.random_sequence_generator import RandomSequenceGenerator
from pquantlib.math.randomnumbers.randomized_lds import RandomizedLDS
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg
from pquantlib.math.randomnumbers.xoshiro256_starstar import Xoshiro256StarStarUniformRng
from pquantlib.math.randomnumbers.ziggurat_gaussian_rng import ZigguratGaussianRng
from pquantlib.methods.montecarlo.gaussian_sequence_generator import (
    InverseCumulativeNormalRsg,
    UniformRandomSequenceGenerator,
)
from pquantlib.methods.montecarlo.multi_path import MultiPath
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.methods.montecarlo.path import Path
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.testing.reference_reader import load
from pquantlib.time.time_grid import TimeGrid
from tests.outcomes import check

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/math/randomnumbers/copied/generators")["cases"]
}
_PROCESS = OrnsteinUhlenbeckProcess(0.5, 0.2, 0.03, 0.05)
_PROCESSES = StochasticProcessArray([_PROCESS, _PROCESS], np.array([[1.0, 0.5], [0.5, 1.0]]))


def _twister() -> MersenneTwisterUniformRng:
    return MersenneTwisterUniformRng(42)


def _uniforms(n: int = 3) -> RandomSequenceGenerator[MersenneTwisterUniformRng]:
    return RandomSequenceGenerator(n, _twister())


def _gaussians(n: int = 3) -> InverseCumulativeRsg[Any, Any]:
    return InverseCumulativeRsg(_uniforms(n))


# the generator, and what is made from it
_MADE: list[tuple[str, Callable[[], Any], Callable[[Any], Any]]] = [
    ("Box-Muller", _twister, BoxMullerGaussianRng),
    ("central limit", _twister, CLGaussianRng),
    ("inverse cumulative", _twister, InverseCumulativeRng),
    ("polar Student", _twister, lambda g: PolarStudentTRng(5.0, g)),
    ("Clayton", _twister, lambda g: ClaytonCopulaRng(g, 1.5)),
    ("Frank", _twister, lambda g: FrankCopulaRng(g, 1.5)),
    ("Farlie-Gumbel-Morgenstern", _twister, lambda g: FarlieGumbelMorgensternCopulaRng(g, 0.5)),
    ("sequence", _twister, lambda g: RandomSequenceGenerator(3, g)),
    ("sequence", _twister, lambda g: UniformRandomSequenceGenerator(3, g)),
    ("inverse cumulative sequence", _uniforms, InverseCumulativeRsg),
    ("inverse cumulative sequence", lambda: UniformRandomSequenceGenerator(3, _twister()), InverseCumulativeNormalRsg),
    ("randomized Sobol", lambda: SobolRsg(3, 42), lambda g: RandomizedLDS(g, _uniforms())),
    ("Sobol, randomized", _uniforms, lambda g: RandomizedLDS(SobolRsg(3, 42), g)),
    ("path", _gaussians, lambda g: PathGenerator(_PROCESS, 1.0, 3, g, True)),
    ("paths", lambda: _gaussians(6), lambda g: MultiPathGenerator(_PROCESSES, TimeGrid.regular(1.0, 3), g, False)),
    ("ziggurat", lambda: Xoshiro256StarStarUniformRng(42), ZigguratGaussianRng),
]


def _draw(generator: Any) -> Any:
    sample = generator.next_sequence() if hasattr(generator, "next_sequence") else generator.next()
    value = getattr(sample, "value", sample)
    if isinstance(value, MultiPath):
        return [list(value[i].values) for i in range(value.asset_number())]
    if isinstance(value, Path):
        return list(value.values)
    return np.asarray(value).tolist()


@pytest.mark.parametrize(("name", "generator", "make"), _MADE, ids=[f"{m[0]}-{i}" for i, m in enumerate(_MADE)])
def test_two_from_one_generator(name: str, generator: Callable[[], Any], make: Callable[[Any], Any]) -> None:
    source = generator()
    _draw(source)
    three = {"first": make(source), "second": make(source), "generator": source}
    drawn: dict[str, list[Any]] = {key: [] for key in three}
    for _ in range(4):
        for key, one in three.items():
            drawn[key].append(_draw(one))
    check(drawn, _CASES[name])


def test_every_case_is_here() -> None:
    assert {name for name, _, _ in _MADE} == _CASES.keys()
