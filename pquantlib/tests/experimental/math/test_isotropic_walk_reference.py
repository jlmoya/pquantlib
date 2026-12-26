"""Steps of the isotropic random walk against C++ v1.44.1.

Reference: ``migration-harness/cpp/probes/java/experimental/math/isotropic_walk_probe.cpp``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pquantlib.experimental.math.isotropic_random_walk import IsotropicRandomWalk
from pquantlib.experimental.math.levy_flight_distribution import LevyFlightDistribution
from pquantlib.experimental.math.std_random import StdMt19937
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import exact

_CASES: list[dict[str, Any]] = load("java/experimental/math/isotropic/walk")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["name"] for case in _CASES])
def test_steps(case: dict[str, Any]) -> None:
    """To the last bit: an optimizer that walks this way leaves the path of C++ after one other bit."""
    inputs = case["inputs"]
    dimension: int = inputs["dimension"]
    numbers: list[int] = inputs["steps"]
    walk = IsotropicRandomWalk(
        StdMt19937(inputs["seed"]),
        LevyFlightDistribution(inputs["xm"], inputs["alpha"]),
        dimension,
        seed=inputs["seed"],
    )
    steps: list[list[float]] = []
    for _ in range(max(numbers) + 1):
        x = np.zeros(dimension, dtype=np.float64)
        walk.next_real(x)
        steps.append([float(xi) for xi in x])
    for number, expected in zip(numbers, case["expected"], strict=True):
        for a, b in zip(steps[number], expected, strict=True):
            exact(a, b)


def test_a_uniform_number_of_zero_gives_an_infinite_step() -> None:
    """``std::pow(0, -1 / alpha)`` is infinite."""

    class Zero(StdMt19937):
        def __call__(self) -> int:
            return 0

    assert LevyFlightDistribution(0.5, 1.5)(Zero(1)) == math.inf


def test_density_of_a_flight_from_zero() -> None:
    """``xm / x`` is 0 / 0 there, and the density no number."""
    assert math.isnan(LevyFlightDistribution(0.0, 1.5).pdf(0.0))
