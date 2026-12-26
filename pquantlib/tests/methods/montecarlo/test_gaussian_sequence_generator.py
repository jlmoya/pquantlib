"""Tests for the Gaussian-sequence generator stack.

# C++ parity: ql/math/randomnumbers/randomsequencegenerator.hpp +
# inversecumulativersg.hpp + rngtraits.hpp (v1.42.1).
"""

from __future__ import annotations

from pquantlib.math.array import total
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.methods.montecarlo.gaussian_sequence_generator import (
    InverseCumulativeNormalRsg,
    UniformRandomSequenceGenerator,
    make_pseudo_random_rsg,
)
from pquantlib.testing import tolerance


def test_uniform_rsg_dimension_and_draws() -> None:
    urng = MersenneTwisterUniformRng(42)
    rsg = UniformRandomSequenceGenerator(5, urng)
    assert rsg.dimension() == 5
    sample = rsg.next_sequence()
    assert sample.value.shape == (5,)
    # Uniforms must be in (0, 1).
    for v in sample.value:
        assert 0.0 < v < 1.0
    assert sample.weight == 1.0


def test_uniform_rsg_last_sequence_caches() -> None:
    urng = MersenneTwisterUniformRng(42)
    rsg = UniformRandomSequenceGenerator(3, urng)
    s1 = rsg.next_sequence()
    s2 = rsg.last_sequence()
    # Same values for the same draw.
    for a, b in zip(s1.value, s2.value, strict=True):
        assert a == b


def test_inverse_cumulative_normal_rsg_gaussianizes() -> None:
    urng = MersenneTwisterUniformRng(42)
    ursg = UniformRandomSequenceGenerator(10000, urng)
    gsg = InverseCumulativeNormalRsg(ursg)
    seq = gsg.next_sequence().value
    mean = total(seq) / len(seq)
    var = total((x - mean) * (x - mean) for x in seq) / len(seq)
    # From C++ with the same seed; the standard error of the mean is 1/sqrt(10000) = 0.01.
    tolerance.tight(mean, -0.0066578131665047339)
    tolerance.tight(var, 0.99917259241552692)


def test_make_pseudo_random_rsg_factory() -> None:
    gsg = make_pseudo_random_rsg(5, 42)
    assert gsg.dimension() == 5
    seq = gsg.next_sequence().value
    assert seq.shape == (5,)
