"""Without a seed, or with seed 0, a generator takes one from ``SeedGenerator``, as in C++ v1.44.1."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from pquantlib.experimental.math.firefly_algorithm import (
    DecreasingGaussianWalk,
    DistributionRandomWalk,
    ExponentialIntensity,
    FireflyAlgorithm,
    GaussianWalk,
    LevyFlightWalk,
)
from pquantlib.experimental.math.isotropic_random_walk import IsotropicRandomWalk
from pquantlib.experimental.math.particle_swarm_optimization import (
    ClubsTopology,
    GlobalTopology,
    LevyFlightInertia,
    ParticleSwarmOptimization,
    SimpleRandomInertia,
    TrivialInertia,
)
from pquantlib.experimental.math.polar_student_t_rng import PolarStudentTRng
from pquantlib.experimental.math.ziggurat_rng import ZigguratRng
from pquantlib.math.optimization.constraint import BoundaryConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.randomnumbers.knuth import KnuthUniformRng
from pquantlib.math.randomnumbers.lecuyer import LecuyerUniformRng
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.seed_generator import SeedGenerator
from pquantlib.math.randomnumbers.xoshiro256_starstar import Xoshiro256StarStarUniformRng

_SEED = 4711
_CRITERIA = EndCriteria(12, 6, 1e-10, 1e-10, 1e-10)


class _Bowl(CostFunction):
    """The sum of squares, with its smallest value away from the middle of the box."""

    def value(self, x: npt.NDArray[np.float64]) -> float:
        return float(sum((v - 0.3) ** 2 for v in x.tolist()))

    def values(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return x - 0.3


def _minimum(optimizer: Any) -> list[float]:
    problem = Problem(_Bowl(), BoundaryConstraint(-1.0, 1.0), np.array([0.5, -0.5]))
    optimizer.minimize(problem, _CRITERIA)
    return problem.current_value.tolist()


def _swarm(inertia: Any) -> list[float]:
    return _minimum(ParticleSwarmOptimization(8, GlobalTopology(), inertia, seed=1))


def _fireflies(walk: Any) -> list[float]:
    return _minimum(FireflyAlgorithm(8, ExponentialIntensity(1.0, 1e-3, 1.0), walk, seed=1))


def _step(walk: Any) -> list[float]:
    out = np.empty(3)
    walk.next_real(out)
    return out.tolist()


def _numbers(rng: Any) -> list[float]:
    return [rng.next().value for _ in range(5)]


def _engine(topology: Any) -> list[int]:
    # what ClubsTopology draws from its engine is out of range in C++ too, see its docstring
    return [vars(topology)["_generator"]()]


def _swarm_optimizer(**seed: int) -> ParticleSwarmOptimization:
    return ParticleSwarmOptimization(8, GlobalTopology(), TrivialInertia(), 2.05, 2.05, None, **seed)


def _firefly_algorithm(**seed: int) -> FireflyAlgorithm:
    return FireflyAlgorithm(8, ExponentialIntensity(1.0, 1e-3, 1.0), GaussianWalk(0.1, seed=1), 4, 1.0, 0.5, **seed)


def _radius(engine: object) -> float:
    return 0.05


_CLASSES: dict[str, tuple[Callable[..., Any], Callable[[Any], list[Any]]]] = {
    "MersenneTwisterUniformRng": (MersenneTwisterUniformRng, _numbers),
    "KnuthUniformRng": (KnuthUniformRng, _numbers),
    "LecuyerUniformRng": (LecuyerUniformRng, _numbers),
    "Xoshiro256StarStarUniformRng": (Xoshiro256StarStarUniformRng, _numbers),
    "ZigguratRng": (ZigguratRng, _numbers),
    "PolarStudentTRng": (partial(PolarStudentTRng, 4.0), _numbers),
    "IsotropicRandomWalk": (partial(IsotropicRandomWalk[object], object(), _radius, 3), _step),
    "ParticleSwarmOptimization": (_swarm_optimizer, _minimum),
    "SimpleRandomInertia": (SimpleRandomInertia, _swarm),
    "LevyFlightInertia": (partial(LevyFlightInertia, 1.5, 1), _swarm),
    "ClubsTopology": (partial(ClubsTopology, 3, 6, 5, 1, 2), _engine),
    "FireflyAlgorithm": (_firefly_algorithm, _minimum),
    "DistributionRandomWalk": (partial(DistributionRandomWalk, _radius), _fireflies),
    "GaussianWalk": (partial(GaussianWalk, 0.1), _fireflies),
    "LevyFlightWalk": (partial(LevyFlightWalk, 1.5), _fireflies),
    "DecreasingGaussianWalk": (partial(DecreasingGaussianWalk, 0.1), _fireflies),
}


@pytest.mark.parametrize("name", list(_CLASSES))
def test_the_default_seed_comes_from_the_seed_generator(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def get(self: SeedGenerator) -> int:
        return _SEED

    monkeypatch.setattr(SeedGenerator, "get", get)
    make, draw = _CLASSES[name]
    actual = draw(make())
    assert actual == draw(make(seed=_SEED))
    assert actual != draw(make(seed=1))
