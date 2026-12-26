"""The functions that give many numbers at once give what the calls one by one give."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.randomnumbers.inverse_cumulative_rsg import InverseCumulativeRsg
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.random_sequence_generator import RandomSequenceGenerator
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg
from pquantlib.methods.montecarlo.brownian_bridge import BrownianBridge


def test_mersenne_twister() -> None:
    one_by_one, together = MersenneTwisterUniformRng(42), MersenneTwisterUniformRng(42)
    expected = [one_by_one.next_real() for _ in range(3000)]
    found = [together.next_real()]
    for count in (0, 1, 623, 624, 625, 1126):
        found.extend(together.next_reals(count).tolist())
    assert found == expected
    assert together.next_int32() == one_by_one.next_int32()


@pytest.mark.parametrize("gray_code", [True, False])
def test_sobol(gray_code: bool) -> None:
    one_by_one = SobolRsg(5, 42, use_gray_code=gray_code)
    together = SobolRsg(5, 42, use_gray_code=gray_code)
    expected = np.array([one_by_one.next_sequence() for _ in range(300)])
    found = np.concatenate([together.next_sequences(count) for count in (1, 2, 40, 257)])
    assert np.array_equal(found, expected)
    assert np.array_equal(together.last_sequence(), one_by_one.last_sequence())
    assert np.array_equal(together.next_sequence(), one_by_one.next_sequence())


def test_inverse_cumulative_normal() -> None:
    uniforms = MersenneTwisterUniformRng(42).next_reals(2000)
    uniforms[:6] = [0.02425, 1.0 - 0.02425, 0.0, 1.0, 1e-300, 1.0 - 2.0**-53]
    found = InverseCumulativeNormal.standard_values(uniforms)
    assert found.tolist() == [InverseCumulativeNormal.standard_value(u) for u in uniforms.tolist()]


def test_brownian_bridge() -> None:
    # The second time is there twice, which gives a step of no length.
    bridge = BrownianBridge.from_times([0.1, 0.5, 0.5, 2.0, 3.0])
    variates = InverseCumulativeNormal.standard_values(MersenneTwisterUniformRng(42).next_reals(60)).reshape(5, 3, 4)
    with np.errstate(all="ignore"):
        found = bridge.transform_columns(variates)
    for i, j in np.ndindex(3, 4):
        assert np.array_equal(found[:, i, j], bridge.transform(variates[:, i, j]), equal_nan=True)


@pytest.mark.parametrize("dimension", [1, 3, 20, 21, 50])
def test_sequences_of_normal_numbers(dimension: int) -> None:
    one_by_one, together = (
        InverseCumulativeRsg(RandomSequenceGenerator.from_seed(dimension, 42), InverseCumulativeNormal())
        for _ in range(2)
    )
    numbers = MersenneTwisterUniformRng(42)
    expected = [[InverseCumulativeNormal.standard_value(numbers.next_real()) for _ in range(dimension)] for _ in range(60)]
    assert [one_by_one.next_sequence().value.tolist() for _ in range(60)] == expected
    found = [sample for count in (1, 2, 57) for sample in together.next_sequences(count)]
    assert [sample.value.tolist() for sample in found] == expected
    assert together.last_sequence().value.tolist() == one_by_one.last_sequence().value.tolist() == expected[-1]
