"""The functions that give many numbers at once give what the calls one by one give."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.math.array import Array
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.randomnumbers.inverse_cumulative_rsg import InverseCumulativeRsg
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.random_sequence_generator import RandomSequenceGenerator
from pquantlib.math.randomnumbers.sobol_brownian_bridge_rsg import (
    Burley2020SobolBrownianBridgeRsg,
    SobolBrownianBridgeRsg,
)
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


def test_sobol_gray_batches_honor_overridden_draws() -> None:
    class MirroredSobol(SobolRsg):
        def next_sequence(self) -> Array:
            return 1.0 - super().next_sequence()

    # QuantLib v1.44.1 sobolrsg.hpp:138-145 caches the unmodified scalar point.
    generator = MirroredSobol(3, 42)
    assert generator.next_sequences(3).tolist() == [
        [0.5, 0.5, 0.5],
        [0.25, 0.75, 0.25],
        [0.75, 0.25, 0.75],
    ]
    assert generator.last_sequence().tolist() == [0.25, 0.75, 0.25]
    assert generator.next_sequences(1).tolist() == [[0.625, 0.625, 0.375]]
    assert generator.next_sequence().tolist() == [0.125, 0.125, 0.875]


@pytest.mark.parametrize("gray_code", [True, False])
def test_empty_sobol_batch(gray_code: bool) -> None:
    # QuantLib v1.44.1 sobolrsg.cpp:78810-78825 repeats the first point without Gray code.
    generator = SobolRsg(3, 42, use_gray_code=gray_code)
    first = [0.5, 0.5, 0.5]
    second = [0.75, 0.25, 0.75] if gray_code else first
    for expected in (first, second, [0.25, 0.75, 0.25]):
        last = generator.last_sequence()
        empty = generator.next_sequences(0)
        assert empty.shape == (0, 3)
        assert empty.dtype == np.float64
        assert np.array_equal(generator.last_sequence(), last)
        assert generator.next_sequence().tolist() == expected


@pytest.mark.parametrize("bridge", [SobolBrownianBridgeRsg, Burley2020SobolBrownianBridgeRsg])
def test_empty_sobol_bridge_batch(
    bridge: type[SobolBrownianBridgeRsg | Burley2020SobolBrownianBridgeRsg],
) -> None:
    generator = bridge(2, 4, seed=42)
    empty = generator.next_sequences(0)
    assert empty.shape == (0, 8)
    assert empty.dtype == np.float64
    assert np.array_equal(generator.last_sequence(), np.zeros(8))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("mt", [0.37454011442605406, 0.18343478778842837, 0.59865848638582975]),
        ("inverse-mt", [-0.31985239197154675, -0.90235263066587656, 0.24987627978810856]),
        ("inverse-gray", [0.0, 0.6744897502234225, -0.6744897502234225]),
        ("inverse-plain", [0.0, 0.0, -0.6744897502234225]),
    ],
)
def test_empty_sample_batch(source: str, expected: list[float]) -> None:
    mt = RandomSequenceGenerator.from_seed(3, 42)
    if source == "mt":
        generator = mt
    elif source == "inverse-mt":
        generator = InverseCumulativeRsg(mt)
    else:
        generator = InverseCumulativeRsg(SobolRsg(3, 42, use_gray_code=source == "inverse-gray"))
    for first_coordinate in expected:
        last = generator.last_sequence()
        assert generator.next_sequences(0) == []
        assert np.array_equal(generator.last_sequence().value, last.value)
        assert generator.last_sequence().weight == last.weight
        assert generator.next_sequence().value[0] == first_coordinate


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
