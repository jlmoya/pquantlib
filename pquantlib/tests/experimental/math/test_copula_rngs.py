"""The copula random-number generators against C++.

Reference: migration-harness/references/java/experimental/math/copula/rng.json
Probe:     migration-harness/cpp/probes/java/experimental/math/copula_rng_probe.cpp

The last three tests are test-suite/copulas.cpp of v1.44.1.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.experimental.math.clayton_copula_rng import ClaytonCopulaRng
from pquantlib.experimental.math.farlie_gumbel_morgenstern_copula_rng import FarlieGumbelMorgensternCopulaRng
from pquantlib.experimental.math.frank_copula_rng import FrankCopulaRng
from pquantlib.math.copulas.clayton import ClaytonCopula
from pquantlib.math.copulas.farlie_gumbel_morgenstern import FarlieGumbelMorgensternCopula
from pquantlib.math.copulas.frank import FrankCopula
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.testing import reference_reader

type _Generator = FarlieGumbelMorgensternCopulaRng | ClaytonCopulaRng | FrankCopulaRng

_CASES: dict[str, list[tuple[float, Any]]] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/experimental/math/copula/rng")["cases"]
}
_GENERATORS: dict[str, Callable[[MersenneTwisterUniformRng, float], _Generator]] = {
    "farlie gumbel morgenstern": FarlieGumbelMorgensternCopulaRng,
    "clayton": ClaytonCopulaRng,
    "frank": FrankCopulaRng,
}


@pytest.mark.parametrize(("name", "theta", "expected"), [(n, t, e) for n, rows in _CASES.items() for t, e in rows])
def test_draws(name: str, theta: float, expected: Any) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as error:
            _GENERATORS[name](MersenneTwisterUniformRng(42), theta)
        assert str(error.value) == expected.removeprefix("error: ")
        return
    generator = _GENERATORS[name](MersenneTwisterUniformRng(42), theta)
    for u1, u2, weight in expected:
        sample = generator.next()
        assert sample.value[0] == u1
        if isinstance(u2, str):
            assert str(sample.value[1]) == u2
        else:
            assert __import__('tolspy3').under((sample.value[1]), (u2), (1.0e-12 * abs(u2)), False, 'pquantlib/tests/experimental/math/test_copula_rngs.py:53'), (theta, sample.value[1], u2)
        assert sample.weight == weight


def _check_samples(generator: _Generator, copula: Callable[[float, float], float]) -> None:
    samples = 50000
    draws = np.array([generator.next().value for _ in range(samples)])
    assert draws.shape == (samples, 2)
    assert bool(np.all((draws >= 0.0) & (draws <= 1.0)))
    # about four times the standard error of the empirical copula
    tolerance = 0.01
    assert __import__('tolspy3').under((float(draws[:, 0].mean())), (0.5), (tolerance), False, 'pquantlib/tests/experimental/math/test_copula_rngs.py:64')
    assert __import__('tolspy3').under((float(draws[:, 1].mean())), (0.5), (tolerance), False, 'pquantlib/tests/experimental/math/test_copula_rngs.py:65')
    for i in range(1, 5):
        for j in range(1, 5):
            x, y = 0.2 * i, 0.2 * j
            empirical = int(np.count_nonzero((draws[:, 0] <= x) & (draws[:, 1] <= y))) / samples
            assert __import__('tolspy3').under((empirical), (copula(x, y)), (tolerance), False, 'pquantlib/tests/experimental/math/test_copula_rngs.py:70'), (x, y)


@pytest.mark.parametrize("theta", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_farlie_gumbel_morgenstern_copula_rng(theta: float) -> None:
    generator = FarlieGumbelMorgensternCopulaRng(MersenneTwisterUniformRng(42), theta)
    _check_samples(generator, FarlieGumbelMorgensternCopula(theta))


@pytest.mark.parametrize("theta", [0.5, 2.0, 5.0])
def test_clayton_copula_rng(theta: float) -> None:
    _check_samples(ClaytonCopulaRng(MersenneTwisterUniformRng(42), theta), ClaytonCopula(theta))


@pytest.mark.parametrize("theta", [-5.0, -1.0, 1.0, 5.0])
def test_frank_copula_rng(theta: float) -> None:
    _check_samples(FrankCopulaRng(MersenneTwisterUniformRng(42), theta), FrankCopula(theta))
