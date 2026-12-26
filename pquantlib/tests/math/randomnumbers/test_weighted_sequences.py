"""By-value generators and sample weights in QuantLib v1.44.1."""

from __future__ import annotations

import pytest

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
