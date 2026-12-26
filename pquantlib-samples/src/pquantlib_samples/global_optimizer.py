"""GlobalOptimizer sample: optimizers that look for the lowest of many minima, on well-known test functions.

The functions are among those of https://en.wikipedia.org/wiki/Test_functions_for_optimization. A global optimizer has
many parameters, which usually have to be tuned.

The end point of the firefly algorithm changes from run to run unless a seed is given, and so does that of the particle swarm
in more than 16 dimensions, whose Sobol numbers then start with random ones. The whole sample takes some minutes.

# C++ parity: Examples/GlobalOptimizer/GlobalOptimizer.cpp (v1.44.1).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.experimental.math.firefly_algorithm import (
    ExponentialIntensity,
    FireflyAlgorithm,
    LevyFlightWalk,
)
from pquantlib.experimental.math.hybrid_simulated_annealing import (
    HybridSimulatedAnnealing,
    LocalOptimizeScheme,
    ResetScheme,
)
from pquantlib.experimental.math.hybrid_simulated_annealing_functors import (
    ProbabilityBoltzmannDownhill,
    ReannealingTrivial,
    SamplerGaussian,
    TemperatureExponential,
)
from pquantlib.experimental.math.particle_swarm_optimization import (
    KNeighbors,
    LevyFlightInertia,
    ParticleSwarmOptimization,
)
from pquantlib.experimental.math.std_random import StdMt19937, StdNormalDistribution
from pquantlib.math import ieee
from pquantlib.math.optimization.constraint import Constraint, NonhomogeneousBoundaryConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.differential_evolution import Configuration, DifferentialEvolution, Strategy
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.optimization.simulated_annealing import SimulatedAnnealing
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng

type _Array = npt.NDArray[np.float64]

DIMENSIONS: Final = (3, 10, 30)

_SEED: Final = 127
_RULE: Final = "=" * 64


def ackley(x: _Array) -> float:
    """The lowest of its many local minima is at 0."""
    p1 = 0.0
    p2 = 0.0
    for xi in x.tolist():
        p1 += xi * xi
        p2 += ieee.cos(math.tau * xi)
    p1 = -0.2 * ieee.sqrt(0.5 * p1)
    p2 *= 0.5
    return math.e + 20.0 - 20.0 * ieee.exp(p1) - ieee.exp(p2)


def ackley_values(x: _Array) -> _Array:
    """The function of each coordinate, for the optimizers that want squares to sum."""
    y = np.empty_like(x)
    for i, xi in enumerate(x.tolist()):
        p1 = -0.2 * ieee.sqrt(0.5 * (xi * xi))
        p2 = 0.5 * ieee.cos(math.tau * xi)
        y[i] = math.e + 20.0 - 20.0 * ieee.exp(p1) - ieee.exp(p2)
    return y


def rosenbrock(x: _Array) -> float:
    """A bent valley; the minimum is at (1, 1, ...)."""
    qassert.require(len(x) > 1, "Input size needs to be higher than 1")
    values = x.tolist()
    result = 0.0
    for i in range(len(values) - 1):
        temp = values[i + 1] - values[i] * values[i]
        result += (values[i] - 1.0) * (values[i] - 1.0) + 100.0 * temp * temp
    return result


def eggholder(x: _Array) -> float:
    """Many local minima without symmetry, in two dimensions; the lowest is at (512, 404.2319)."""
    qassert.require(len(x) == 2, "Input size needs to be equal to 2")
    x0, x1 = x.tolist()
    p = x1 + 47.0
    return -p * ieee.sin(ieee.sqrt(abs(0.5 * x0 + p))) - x0 * ieee.sin(ieee.sqrt(abs(x0 - p)))


class _TestFunction(CostFunction):
    def __init__(self, f: Callable[[_Array], float], fs: Callable[[_Array], _Array] | None = None) -> None:
        self._f = f
        self._fs = fs

    def value(self, x: _Array) -> float:
        return self._f(x)

    def values(self, x: _Array) -> _Array:
        if self._fs is None:
            raise RuntimeError("Invalid function")
        return self._fs(x)


def _print_function(problem: Problem, x: _Array) -> None:
    print(f" f({', '.join(f'{xi:g}' for xi in x)}) = {problem.value(x):g}")


def _minimize(
    method: OptimizationMethod,
    f: CostFunction,
    end_criteria: EndCriteria,
    start: _Array,
    constraint: Constraint,
    optimum: _Array,
) -> None:
    print("Starting point: ", end="")
    problem = Problem(f, constraint, start)
    _print_function(problem, start)
    method.minimize(problem, end_criteria)
    print("End point: ", end="")
    _print_function(problem, problem.current_value)
    print("Global optimum: ", end="")
    _print_function(problem, optimum)
    print(_RULE)


def _box(dimension: int, low: float, high: float) -> Constraint:
    return NonhomogeneousBoundaryConstraint(np.full(dimension, low), np.full(dimension, high))


def _end_criteria(max_steps: int, static_steps: int) -> EndCriteria:
    return EndCriteria(max_steps, static_steps, 1.0e-8, 1.0e-8, 1.0e-8)


# The C++ examples use libstdc++ on Linux and libc++ on macOS. They consume different
# numbers of random words for an index and use opposite orders for a pair of normals.
_LIBSTDCXX: Final = sys.platform == "linux"


class FireflySearch(FireflyAlgorithm):
    """Fireflies with a differential evolution subpopulation of 40."""

    agents = 150
    vola = 1.5
    intensity = 1.0

    def __init__(self, seed: int | None) -> None:
        super().__init__(
            self.agents,
            ExponentialIntensity(10.0, 1e-8, self.intensity),
            LevyFlightWalk(self.vola, 0.5, 1.0, _SEED),
            40,
            seed=seed,
        )

    def _draw_index(self, lo: int, hi: int) -> int:
        if not _LIBSTDCXX:
            return super()._draw_index(lo, hi)
        # libstdc++ scales a 32-bit word by the interval length. Reject the
        # incomplete part of the range so every index has the same probability.
        span = hi - lo + 1
        threshold = (1 << 32) % span
        while True:
            product = self._index_rng() * span
            if (product & 0xFFFFFFFF) >= threshold:
                return lo + (product >> 32)


class _GnuNormal(StdNormalDistribution):
    """Return y before x from each Marsaglia polar pair."""

    def __init__(self) -> None:
        super().__init__()
        self._spare: float | None = None

    def __call__(self, engine: StdMt19937) -> float:
        if self._spare is not None:
            value, self._spare = self._spare, None
            return value
        self._spare = super().__call__(engine)
        return super().__call__(engine)


class GaussianSampler(SamplerGaussian):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        if _LIBSTDCXX:
            self._distribution = _GnuNormal()


def firefly(seed: int | None) -> None:
    dimension = 2
    method = FireflySearch(seed)
    print(
        f"Function eggholder, Agents: {method.agents}, Vola: {method.vola:g}, Intensity: {method.intensity:g}"
    )
    _minimize(
        method,
        _TestFunction(eggholder),
        _end_criteria(5000, 1000),
        np.zeros(dimension),
        _box(dimension, -512.0, 512.0),
        np.array([512.0, 404.2319]),
    )


def simulated_annealing(dimension: int, max_steps: int, static_steps: int) -> None:
    """No configuration is known with which this method finds the optimum of the function."""
    factor = 0.1
    temperature = 350.0
    epsilon = 0.99
    steps = 1000
    print(
        f"Function ackley, Lambda: {factor:g}, Temperature: {temperature:g}, Epsilon: {epsilon:g}, "
        f"Iterations: {steps}"
    )
    _minimize(
        SimulatedAnnealing.constant_factor(
            factor, temperature, epsilon, steps, MersenneTwisterUniformRng(_SEED)
        ),
        _TestFunction(ackley, ackley_values),
        _end_criteria(max_steps, static_steps),
        np.full(dimension, 1.5),
        _box(dimension, -5.0, 5.0),
        np.zeros(dimension),
    )


def gaussian_simulated_annealing(
    dimension: int, initial_temperature: float, final_temperature: float, reset_steps: int
) -> None:
    """Simulated annealing that starts a local optimizer at each new point."""
    reset_scheme = ResetScheme.ResetToBestPoint
    print(
        f"Function: ackley, Dimensions: {dimension}, Initial temp:{initial_temperature:g}, "
        f"Final temp:{final_temperature:g}, Reset scheme:{int(reset_scheme)}, Reset steps:{reset_steps}"
    )
    method = HybridSimulatedAnnealing(
        GaussianSampler(_SEED),
        ProbabilityBoltzmannDownhill(_SEED),
        TemperatureExponential(initial_temperature, dimension),
        ReannealingTrivial(),
        initial_temperature,
        final_temperature,
        50,
        reset_scheme,
        reset_steps,
        LevenbergMarquardt(),
        LocalOptimizeScheme.EveryNewPoint,
    )
    _minimize(
        method,
        _TestFunction(ackley, ackley_values),
        _end_criteria(500, 200),
        np.full(dimension, 1.5),
        _box(dimension, -5.0, 5.0),
        np.zeros(dimension),
    )


def particle_swarm(dimension: int) -> None:
    agents = 100
    neighbors = 25
    threshold = 500
    print(
        f"Function: rosenbrock, Dimensions: {dimension}, Agents: {agents}, K-neighbors: {neighbors}, "
        f"Threshold: {threshold}"
    )
    method = ParticleSwarmOptimization(
        agents, KNeighbors(neighbors), LevyFlightInertia(1.5, threshold, _SEED), 2.05, 2.05, seed=_SEED
    )
    _minimize(
        method,
        _TestFunction(rosenbrock),
        _end_criteria(10000, 1000),
        np.zeros(dimension),
        _box(dimension, -1.0, 4.0),
        np.ones(dimension),
    )


def differential_evolution(dimension: int, agents: int) -> None:
    probability = 0.3
    stepsize_weight = 0.6
    print(
        f"Function: rosenbrock, Dimensions: {dimension}, Agents: {agents}, Probability: {probability:g}, "
        f"StepsizeWeight: {stepsize_weight:g}, Strategy: BestMemberWithJitter"
    )
    configuration = (
        Configuration()
        .with_bounds(True)
        .with_crossover_probability(probability)
        .with_population_members(agents)
        .with_stepsize_weight(stepsize_weight)
        .with_strategy(Strategy.BestMemberWithJitter)
        .with_seed(_SEED)
    )
    _minimize(
        DifferentialEvolution(configuration),
        _TestFunction(rosenbrock),
        _end_criteria(5000, 1000),
        np.zeros(dimension),
        _box(dimension, -4.0, 4.0),
        np.ones(dimension),
    )


def _print_title(text: str) -> None:
    print("+" * 64)
    print(text)
    print("-" * 64)


def run(dimensions: Sequence[int] = DIMENSIONS, firefly_seed: int | None = None) -> None:
    print()
    _print_title("Firefly Algorithm Test")
    firefly(firefly_seed)

    _print_title("Hybrid Simulated Annealing Test")
    for dimension in dimensions:
        if dimension == 3:
            gaussian_simulated_annealing(dimension, 1000.0, 0.1, 150)
        else:
            gaussian_simulated_annealing(dimension, 1000.0, 0.001, 1500)

    _print_title("Particle Swarm Optimization Test")
    for dimension in dimensions:
        particle_swarm(dimension)

    _print_title("Simulated Annealing Test")
    for dimension in dimensions:
        simulated_annealing(dimension, 10000, 4000)

    _print_title("Differential Evolution Test")
    for dimension in dimensions:
        differential_evolution(dimension, 50 if dimension == 3 else 15 * dimension)


if __name__ == "__main__":
    run()
