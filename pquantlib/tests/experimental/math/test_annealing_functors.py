"""The functors of ``HybridSimulatedAnnealing`` draw the same random numbers as in C++.

Reference: ``migration-harness/cpp/probes/java/experimental/math/annealing_functors_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pytest

from pquantlib.experimental.math.hybrid_simulated_annealing import HybridSimulatedAnnealing, ResetScheme
from pquantlib.experimental.math.hybrid_simulated_annealing_functors import (
    ProbabilityBoltzmann,
    ProbabilityBoltzmannDownhill,
    ReannealingFiniteDifferences,
    SamplerCauchy,
    SamplerGaussian,
    SamplerLogNormal,
    SamplerMirrorGaussian,
    SamplerRingGaussian,
    SamplerVeryFastAnnealing,
    TemperatureBoltzmann,
    TemperatureCauchy,
    TemperatureCauchy1D,
    TemperatureExponential,
    TemperatureVeryFastAnnealing,
)
from pquantlib.experimental.math.std_random import StdMt19937
from pquantlib.math.array import Array
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.problem import Problem
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/experimental/math/annealing/functors")["cases"]
}
_LOWER, _UPPER = np.array([-1.0, -2.0, 0.0]), np.array([1.5, 0.5, 2.0])

_SAMPLERS: dict[str, Callable[[int], Callable[[Array, Array, Array], None]]] = {
    "SamplerLogNormal": SamplerLogNormal,
    "SamplerGaussian": SamplerGaussian,
    "SamplerRingGaussian": lambda seed: SamplerRingGaussian(_LOWER, _UPPER, seed),
    "SamplerMirrorGaussian": lambda seed: SamplerMirrorGaussian(_LOWER, _UPPER, seed),
    "SamplerCauchy": SamplerCauchy,
    "SamplerVeryFastAnnealing": lambda seed: SamplerVeryFastAnnealing(_LOWER, _UPPER, seed),
}
_TEMPERATURES: dict[str, Callable[[], Callable[[Array, Array, Array], None]]] = {
    "TemperatureBoltzmann": lambda: TemperatureBoltzmann(5.0, 3),
    "TemperatureCauchy": lambda: TemperatureCauchy(5.0, 3),
    "TemperatureCauchy1D": lambda: TemperatureCauchy1D(5.0, 3),
    "TemperatureExponential": lambda: TemperatureExponential(5.0, 3),
    "TemperatureVeryFastAnnealing": lambda: TemperatureVeryFastAnnealing(5.0, 0.01, 100.0, 3),
}


def _check(actual: Iterable[float], expected: list[float | None]) -> None:
    for a, e in zip(actual, expected, strict=True):
        if e is None:
            assert not math.isfinite(a)
        else:
            tolerance.tight(float(a), e)


@pytest.mark.parametrize("name", [n for n, c in _CASES.items() if "engine" in c["inputs"]])
def test_the_engine_takes_every_seed(name: str) -> None:
    engine = StdMt19937(_CASES[name]["inputs"]["seed"])
    assert [engine() for _ in range(5)] == _CASES[name]["expected"]


@pytest.mark.parametrize("name", [n for n, c in _CASES.items() if "sampler" in c["inputs"]])
def test_points_match_cpp(name: str) -> None:
    case = _CASES[name]
    sampler = _SAMPLERS[case["inputs"]["sampler"]](case["inputs"]["seed"])
    current = np.array([0.5, -0.75, 1.0])
    for t, expected in zip((0.1, 0.5, 2.0, 0.01, 1.0), case["expected"], strict=True):
        point = np.zeros(3)
        sampler(point, current, np.array([t, 2.0 * t, 0.25 * t]))
        _check(point, expected)
        current = point


@pytest.mark.parametrize("name", [n for n, c in _CASES.items() if "probability" in c["inputs"]])
def test_decisions_match_cpp(name: str) -> None:
    inputs = _CASES[name]["inputs"]
    kind = {c.__name__: c for c in (ProbabilityBoltzmann, ProbabilityBoltzmannDownhill)}[inputs["probability"]]
    accept = kind(inputs["seed"])
    tries = [
        (1.5, 1.0), (1.1, 0.5), (5000.0, 1.0), (1.0, 1.0), (0.5, 1.0), (1.2, 0.3), (1.0, 0.0), (2.0, 0.0), (1.1, 1.0)
    ]  # fmt: skip
    assert [accept(1.0, value, np.array([0.5 * t, t])) for value, t in tries] == _CASES[name]["expected"]


@pytest.mark.parametrize("name", _TEMPERATURES)
def test_temperatures_match_cpp(name: str) -> None:
    schedule = _TEMPERATURES[name]()
    for k, expected in zip((1.0, 2.0, 10.0, 350.0), _CASES[name]["expected"], strict=True):
        new = np.zeros(3)
        schedule(new, np.full(3, 5.0), np.array([k, k + 1.0, 2.0 * k]))
        _check(new, expected)


class _Valley(CostFunction):
    def value(self, x: Array) -> float:
        total = 0.0
        for i, v in enumerate(x.tolist()):
            total += (i + 1.0) * (v - 0.25) * (v - 0.25) + 0.1 * math.sin(9.0 * v)
        return total

    def values(self, x: Array) -> Array:
        return np.array([self.value(x)])


_OPTIMIZATIONS: dict[str, Callable[[], HybridSimulatedAnnealing]] = {
    "GaussianSimulatedAnnealing": lambda: HybridSimulatedAnnealing(
        SamplerGaussian(3),
        ProbabilityBoltzmannDownhill(4),
        TemperatureExponential(2.0, 3),
        start_temperature=2.0,
        reset_steps=20,
        local_optimizer=None,
    ),
    "GaussianSimulatedReAnnealing": lambda: HybridSimulatedAnnealing(
        SamplerGaussian(3),
        ProbabilityBoltzmannDownhill(4),
        TemperatureExponential(2.0, 3),
        ReannealingFiniteDifferences(2.0, 3),
        start_temperature=2.0,
        re_anneal_steps=10,
        reset_scheme=ResetScheme.ResetToOrigin,
        reset_steps=25,
        local_optimizer=None,
    ),
    "VeryFastSimulatedReAnnealing": lambda: HybridSimulatedAnnealing(
        SamplerVeryFastAnnealing(_LOWER, _UPPER, 3),
        ProbabilityBoltzmannDownhill(4),
        TemperatureVeryFastAnnealing(2.0, 0.01, 100.0, 3),
        ReannealingFiniteDifferences(2.0, 3, _LOWER, _UPPER),
        start_temperature=2.0,
        re_anneal_steps=10,
        reset_scheme=ResetScheme.NoResetScheme,
        reset_steps=25,
        local_optimizer=None,
    ),
}


@pytest.mark.parametrize("name", _OPTIMIZATIONS)
def test_optimizations_match_cpp(name: str) -> None:
    expected = _CASES[name]["expected"]
    problem = Problem(_Valley(), NoConstraint(), np.array([1.0, -1.5, 0.5]))
    end = _OPTIMIZATIONS[name]().minimize(problem, EndCriteria(120, 60, 1e-8, 1e-8, 1e-8))
    assert end == Type(expected["type"])
    _check(problem.current_value, expected["point"])
    tolerance.tight(problem.function_value, expected["value"])
