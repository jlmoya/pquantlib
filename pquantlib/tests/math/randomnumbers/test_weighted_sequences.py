"""By-value generators and sample weights in QuantLib v1.44.1."""

from __future__ import annotations

import pytest

from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.randomnumbers.inverse_cumulative_rsg import InverseCumulativeRsg
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.random_number_generator import Sample
from pquantlib.math.randomnumbers.random_sequence_generator import RandomSequenceGenerator
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.testing import reference_reader, tolerance


class _Weighted(MersenneTwisterUniformRng):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.weight = 0.5

    def next(self) -> Sample:
        return Sample(self.next_real(), self.weight)


class _SlottedWeighted(_Weighted):
    __slots__ = ("weights",)

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.weights = [self.weight]

    def next(self) -> Sample:
        return Sample(self.next_real(), self.weights[0])


@pytest.mark.parametrize(
    ("dimension", "weight"), [(3, 0.125), (20, 9.5367431640625e-7), (21, 4.76837158203125e-7)]
)
def test_copied_weighted_generator(dimension: int, weight: float) -> None:
    # QuantLib v1.44.1 randomsequencegenerator.hpp:53-59,70-77,85-87.
    source = _Weighted(42)
    generator = RandomSequenceGenerator(dimension, source)
    source.weight = 1.0
    sample = generator.next_sequence()
    tolerance.exact(sample.value[0], 0.37454011442605406)
    tolerance.exact(sample.weight, weight)
    tolerance.exact(generator.last_sequence().weight, weight)


def test_copied_generator_across_twist() -> None:
    source = _SlottedWeighted(42)
    for _ in range(623):
        source.next_real()
    generator = RandomSequenceGenerator(3, source)
    source.weights[0] = 1.0
    sample = generator.next_sequence()
    tolerance.exact(sample.weight, 0.125)
    # QuantLib v1.44.1 mt19937uniformrng.hpp:56-71, draws 624 through 626.
    expected = [0.25086053309496492, 0.025350743089802563, 0.18433367309626192]
    assert sample.value.tolist() == expected
    assert [source.next_real() for _ in range(3)] == expected


class _HalfWeight(MersenneTwisterUniformRng):
    def next(self) -> Sample:
        return Sample(self.next_real(), 0.5)


def test_seeded_weighted_paths() -> None:
    # QuantLib v1.44.1 pathgenerator.hpp:125-137 uses the last weight for the antithetic path.
    generator = RandomSequenceGenerator.from_seed(21, 42, _HalfWeight)
    process = OrnsteinUhlenbeckProcess(0.1, 0.2, 0.03, 0.05)
    paths = PathGenerator(process, 1.0, 21, generator)
    tolerance.exact(paths.next().weight, 4.76837158203125e-7)
    tolerance.exact(paths.antithetic().weight, 4.76837158203125e-7)


def test_weighted_batch() -> None:
    cases = reference_reader.load("v143/math/randomnumbers")["random_sequence_generator"]
    case = next(c for c in cases if c["dimension"] == 3 and c["seed"] == 42)
    generator = RandomSequenceGenerator.from_seed(3, 42, _HalfWeight)
    samples = generator.next_sequences(len(case["sequences"]))
    for sample, expected in zip(samples, case["sequences"], strict=True):
        assert sample.value.tolist() == expected["value"]
        tolerance.exact(sample.weight, 0.125)
    tolerance.exact(generator.last_sequence().weight, 0.125)
    assert generator.last_sequence().value.tolist() == case["sequences"][-1]["value"]


class _Quantile:
    def __init__(self) -> None:
        self.width = 1.0

    def __call__(self, u: float) -> float:
        return self.width * u


def test_explicit_inverse_is_copied() -> None:
    # QuantLib v1.44.1 inversecumulativersg.hpp:78-91 stores ICD_ by value.
    quantile = _Quantile()
    uniforms = RandomSequenceGenerator(3, MersenneTwisterUniformRng(42))
    generator = InverseCumulativeRsg(uniforms, quantile)
    quantile.width = 2.0
    sample = generator.next_sequence()
    tolerance.exact(sample.value[0], 0.37454011442605406)
    tolerance.exact(sample.weight, 1.0)


class _UniformQuantile(InverseCumulativeNormal):
    def __call__(self, x: float) -> float:
        return 2.0 * x


@pytest.mark.parametrize(
    ("dimension", "count", "weight"),
    [(20, 1, 9.5367431640625e-7), (21, 1, 4.76837158203125e-7), (3, 7, 0.125)],
)
def test_overridden_quantile(dimension: int, count: int, weight: float) -> None:
    # QuantLib v1.44.1 inversecumulativersg.hpp:85-92, seven scalar draws of dimension three.
    rows = [
        [0.7490802288521081, 1.5930859686341137, 1.9014286233577877],
        [0.36686957557685673, 1.4639878768939525, 1.5593819951172918],
        [1.1973169727716595, 1.1937003231141716, 0.3120372772682458],
        [0.8916655152570456, 0.3119890477973968, 0.19994984124787152],
        [0.11616722238250077, 0.9184977759141475, 1.732352297520265],
        [0.6674172228667885, 1.2022300229873508, 0.28573362878523767],
        [1.4161451568361372, 1.3017769467551261, 0.04116899776272476],
    ]
    uniforms = RandomSequenceGenerator.from_seed(dimension, 42, _HalfWeight)
    generator = InverseCumulativeRsg(uniforms, _UniformQuantile())
    if count == 1:
        samples = [generator.next_sequence()]
        expected = [[x for row in rows for x in row][:dimension]]
    else:
        samples = generator.next_sequences(count)
        expected = rows
    for sample, values in zip(samples, expected, strict=True):
        tolerance.exact(sample.weight, weight)
        assert sample.value.tolist() == values
    last = generator.last_sequence()
    tolerance.exact(last.weight, weight)
    assert last.value.tolist() == expected[-1]
