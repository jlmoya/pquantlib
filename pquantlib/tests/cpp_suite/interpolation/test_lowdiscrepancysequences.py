"""Low-discrepancy sequences: their points, their discrepancy, skipping, and integrals in many dimensions.

# C++ parity: test-suite/lowdiscrepancysequences.cpp (v1.44.1).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np

from pquantlib.math.array import Array
from pquantlib.math.ieee import log10
from pquantlib.math.randomnumbers.burley_2020_sobol_rsg import Burley2020SobolRsg
from pquantlib.math.randomnumbers.faure_rsg import FaureRsg
from pquantlib.math.randomnumbers.halton import HaltonRsg
from pquantlib.math.randomnumbers.lattice_rsg import LatticeRsg
from pquantlib.math.randomnumbers.lattice_rules import LatticeRule
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.random_number_generator import UniformSequenceGenerator, sequence_parts
from pquantlib.math.randomnumbers.random_sequence_generator import RandomSequenceGenerator
from pquantlib.math.randomnumbers.randomized_lds import RandomizedLDS
from pquantlib.math.randomnumbers.seed_generator import SeedGenerator
from pquantlib.math.randomnumbers.sobol_rsg import PPMT_MAX_DIM, DirectionIntegers, SobolRsg
from pquantlib.math.randomnumbers.sobol_tables import primitive_polynomials
from pquantlib.math.statistics.discrepancy_statistics import DiscrepancyStatistics
from pquantlib.math.statistics.sequence_statistics import SequenceStatistics

# One row for each dimension, and in it the discrepancies of the first 2^10 - 1, 2^11 - 1, ... points.
_DIMENSIONS = (2, 3, 5, 10, 15, 30, 50, 100)
_MERSENNE_TWISTER = (
    (8.84e-3, 5.42e-3, 5.23e-3, 4.47e-3, 4.75e-3, 3.11e-3, 2.97e-3),
    (7.02e-3, 4.94e-3, 4.82e-3, 4.91e-3, 3.33e-3, 2.80e-3, 2.62e-3),
    (4.28e-3, 3.48e-3, 2.48e-3, 1.98e-3, 1.57e-3, 1.39e-3, 6.33e-4),
    (8.83e-4, 6.56e-4, 4.87e-4, 3.37e-4, 3.06e-4, 1.73e-4, 1.43e-4),
    (1.63e-4, 1.12e-4, 8.36e-5, 6.09e-5, 4.34e-5, 2.95e-5, 2.10e-5),
    (4.38e-7, 3.25e-7, 4.47e-7, 2.85e-7, 2.03e-7, 1.50e-7, 1.17e-7),
    (3.27e-10, 2.42e-10, 1.47e-10, 1.98e-10, 2.31e-10, 1.30e-10, 8.09e-11),
    (5.30e-19, 7.29e-19, 3.71e-19, 3.33e-19, 1.33e-17, 6.70e-18, 3.36e-18),
)
_PLAIN_HALTON = (
    (1.26e-3, 6.73e-4, 3.35e-4, 1.91e-4, 1.11e-4, 5.05e-5, 2.42e-5),
    (1.63e-3, 9.62e-4, 4.83e-4, 2.67e-4, 1.41e-4, 7.64e-5, 3.93e-5),
    (1.93e-3, 1.23e-3, 6.89e-4, 4.22e-4, 2.13e-4, 1.25e-4, 7.17e-5),
    (1.23e-3, 6.89e-4, 4.03e-4, 2.83e-4, 1.61e-4, 1.08e-4, 6.69e-5),
    (5.75e-4, 3.12e-4, 1.70e-4, 9.89e-5, 5.33e-5, 3.45e-5, 2.11e-5),
    (4.45e-4, 2.23e-4, 1.11e-4, 5.56e-5, 2.78e-5, 1.39e-5, 6.95e-6),
    (4.04e-4, 2.02e-4, 1.01e-4, 5.05e-5, 2.52e-5, 1.26e-5, 6.31e-6),
    (3.63e-4, 1.81e-4, 9.07e-5, 4.53e-5, 2.27e-5, 1.13e-5, 5.66e-6),
)
_RANDOM_START_HALTON = (
    (1.08e-3, 6.40e-4),
    (1.48e-3, 7.77e-4),
    (1.74e-3, 1.08e-3),
    (7.89e-4, 5.33e-4),
    (2.09e-4, 1.30e-4),
    (4.42e-7, 4.64e-7),
    (1.93e-10, 6.82e-10),
    (9.85e-20, 8.34e-19),
)
_RANDOM_SHIFT_HALTON = (
    (1.32e-3, 7.25e-4),
    (1.96e-3, 1.03e-3),
    (2.02e-3, 1.36e-3),
    (9.25e-4, 6.40e-4),
    (1.75e-4, 1.19e-4),
    (8.11e-7, 6.05e-7),
    (1.14e-10, 1.25e-10),
    (3.36e-19, 2.19e-19),
)
_RANDOM_START_RANDOM_SHIFT_HALTON = (
    (1.35e-3, 9.43e-4),
    (2.17e-3, 1.54e-3),
    (2.11e-3, 1.25e-3),
    (8.41e-4, 5.42e-4),
    (1.66e-4, 1.34e-4),
    (1.85e-6, 1.03e-6),
    (2.92e-10, 5.02e-10),
    (4.44e-19, 2.24e-19),
)
_JAECKEL = (
    (8.33e-4, 4.32e-4, 2.24e-4, 1.12e-4, 5.69e-5, 2.14e-5),
    (1.21e-3, 6.37e-4, 3.40e-4, 1.75e-4, 9.21e-5, 4.79e-5, 2.56e-5),
    (1.59e-3, 9.55e-4, 5.33e-4, 3.22e-4, 1.63e-4, 9.41e-5, 5.19e-5),
    (7.08e-4, 5.31e-4, 3.60e-4, 2.18e-4, 1.57e-4, 1.12e-4, 6.39e-5),
    (1.59e-4, 1.23e-4, 7.73e-5, 5.51e-5, 3.91e-5, 2.73e-5, 1.96e-5),
    (6.43e-7, 5.28e-7, 3.88e-7, 2.49e-7, 2.09e-7, 1.55e-7, 1.07e-7),
    (2.98e-10, 2.91e-10, 2.62e-10, 1.53e-10, 1.48e-10, 1.15e-10, 8.41e-11),
    (1.26e-18, 1.55e-18, 8.46e-19, 4.43e-19, 4.04e-19, 2.44e-19, 4.86e-19),
)
_SOBOL_LEVITAN = (
    *_JAECKEL[:3],
    (7.01e-4, 5.10e-4, 3.28e-4, 2.21e-4, 1.57e-4, 1.08e-4, 6.38e-5),
    (1.48e-4, 1.06e-4, 8.19e-5, 6.29e-5, 4.16e-5, 2.54e-5, 1.73e-5),
    (1.03e-6, 6.06e-7, 3.81e-7, 2.71e-7, 2.68e-7, 1.73e-7, 1.21e-7),
    (3.11e-10, 2.52e-10, 1.61e-10, 1.54e-10, 1.11e-10, 8.60e-11, 1.17e-10),
    (1.17e-18, 2.65e-18, 1.45e-18, 7.28e-19, 6.33e-19, 3.36e-19, 3.43e-19),
)
_SOBOL_LEVITAN_LEMIEUX = (
    *_SOBOL_LEVITAN[:6],
    (4.57e-10, 6.84e-10, 3.68e-10, 2.20e-10, 1.81e-10, 1.14e-10, 8.31e-11),
    (8.79e-19, 4.60e-19, 6.69e-19, 7.17e-19, 5.81e-19, 2.97e-19, 2.64e-19),
)
_UNIT = (
    (8.33e-4, 4.32e-4, 2.24e-4, 1.12e-4, 5.69e-5, 2.14e-5),
    (1.21e-3, 6.37e-4, 3.40e-4, 1.75e-4, 9.21e-5, 4.79e-5, 2.56e-5),
    (1.85e-3, 9.39e-4, 5.19e-4, 2.99e-4, 1.75e-4, 9.51e-5, 5.55e-5),
    (7.67e-4, 4.92e-4, 3.47e-4, 2.34e-4, 1.39e-4, 9.47e-5, 5.72e-5),
    (2.24e-4, 1.39e-4, 9.86e-5, 6.02e-5, 4.39e-5, 3.06e-5, 2.32e-5),
    (4.35e-5, 2.17e-5, 1.09e-5, 5.43e-6, 2.73e-6, 1.37e-6, 6.90e-7),
    (1.63e-5, 8.14e-6, 4.07e-6, 2.04e-6, 1.02e-6, 5.09e-7, 2.54e-7),
    (4.97e-6, 2.48e-6, 1.24e-6, 6.20e-7, 3.10e-7, 1.55e-7, 7.76e-8),
)
# "7 discrepancy measures for each dimension of all sequence generators would take a few days"
_DISCREPANCY_MEASURES = 1


def test_seed_generator() -> None:
    SeedGenerator.instance().get()


def test_polynomials_modulo_two() -> None:
    """The number of primitive polynomials of each degree, up to the number of dimensions."""
    counts = (1, 1, 2, 2, 6, 6, 18, 16, 48, 60, 176, 144, 630, 756, 1800, 2048, 7710, 7776)
    assert tuple(map(len, primitive_polynomials())) == counts
    assert sum(counts) == PPMT_MAX_DIM


def test_randomized_low_discrepancy_sequence() -> None:
    """The three ways to make a sequence in the largest number of dimensions."""
    sobol = SobolRsg(PPMT_MAX_DIM)
    pseudo_random = RandomSequenceGenerator(PPMT_MAX_DIM, MersenneTwisterUniformRng())
    for rsg in (
        RandomizedLDS.from_dimensionality(PPMT_MAX_DIM),
        RandomizedLDS(sobol, pseudo_random),
        RandomizedLDS(sobol),
    ):
        assert len(rsg.next_sequence().value) == PPMT_MAX_DIM
        assert len(rsg.last_sequence().value) == PPMT_MAX_DIM
        rsg.next_randomizer()


def test_randomized_lattices() -> None:
    """The mean over 32 random shifts is within four standard deviations of 0.5."""
    max_dim = 30
    n = 1024
    failures: list[str] = []
    for rule in LatticeRule.Type:
        lattice = LatticeRsg(max_dim, LatticeRule.get_rule(rule, n), n)
        rsg = RandomSequenceGenerator(max_dim, MersenneTwisterUniformRng(12345678))
        randomized = RandomizedLDS(lattice, rsg)
        outer_stats = SequenceStatistics(max_dim)
        for _ in range(32):
            inner_stats = SequenceStatistics(max_dim)
            for _ in range(n):
                inner_stats.add(randomized.next_sequence().value.tolist())
            outer_stats.add(inner_stats.mean())
            randomized.next_randomizer()

        for i, (mean, error) in enumerate(zip(outer_stats.mean(), outer_stats.error_estimate(), strict=True)):
            if not abs((mean - 0.5) / error) <= 4.0:
                failures.append(f"rule {rule.name}, dimension {i}: mean {mean}, error estimate {error}")
    assert not failures, "\n".join(failures)


# The van der Corput sequence modulo two without zero, as the generators with a Gray code order it.
_VAN_DER_CORPUT_GRAY = (
    *(0.50000, 0.75000, 0.25000, 0.37500, 0.87500, 0.62500, 0.12500),
    *(0.18750, 0.68750, 0.93750, 0.43750, 0.31250, 0.81250, 0.56250, 0.06250),
    *(0.09375, 0.59375, 0.84375, 0.34375, 0.46875, 0.96875, 0.71875, 0.21875),
    *(0.15625, 0.65625, 0.90625, 0.40625, 0.28125, 0.78125, 0.53125, 0.03125),
)


def _wrong_points(rsg: UniformSequenceGenerator, *expected: Sequence[float]) -> list[str]:
    """Differences of the points from ``expected``, one sequence for each dimension."""
    failures: list[str] = []
    for i, references in enumerate(zip(*expected, strict=False), 1):
        point = [float(x) for x in sequence_parts(rsg.next_sequence())[0]]
        if not all(abs(x - y) <= 1.0e-15 for x, y in zip(point, references, strict=True)):
            failures.append(f"{type(rsg).__name__}, {len(expected)} dimensions, draw {i}: {point}, not {references}")
    return failures


def _wrong_sizes(rsg: UniformSequenceGenerator) -> list[str]:
    sizes = [len(sequence_parts(rsg.next_sequence())[0]) for _ in range(100)]
    return [f"{type(rsg).__name__}: {size} dimensions" for size in sizes if size != PPMT_MAX_DIM]


def _means(rsg: UniformSequenceGenerator, base: int, cycles: int) -> list[list[float]]:
    """The mean of each dimension at the end of each cycle, at ``base^j - 1`` points."""
    statistics = SequenceStatistics(rsg.dimension())
    means: list[list[float]] = []
    for j in range(1, cycles + 1):
        while statistics.samples() < base**j - 1:
            statistics.add([float(x) for x in sequence_parts(rsg.next_sequence())[0]])
        means.append(statistics.mean())
    return means


def test_sobol() -> None:
    failures = _wrong_sizes(SobolRsg(PPMT_MAX_DIM, 123456))
    for cycle, means in enumerate(_means(SobolRsg(33, 123456), 2, 4), 2):
        failures += [
            f"dimension {i} at the end of cycle {cycle}: mean {mean}"
            for i, mean in enumerate(means, 1)
            if not abs(mean - 0.5) <= 1.0e-15
        ]
    failures += _wrong_points(SobolRsg(1), _VAN_DER_CORPUT_GRAY)
    assert not failures, "\n".join(failures)


def test_faure() -> None:
    """In two dimensions the points of the code of E. Thiemard, in three those in the book of Glasserman, page 299."""
    failures = _wrong_sizes(FaureRsg(PPMT_MAX_DIM))
    failures += _wrong_points(FaureRsg(1), _VAN_DER_CORPUT_GRAY)
    second_of_two = (
        *(0.50000, 0.25000, 0.75000, 0.37500, 0.87500, 0.12500, 0.62500),
        *(0.31250, 0.81250, 0.06250, 0.56250, 0.18750, 0.68750, 0.43750, 0.93750),
        *(0.46875, 0.96875, 0.21875, 0.71875, 0.09375, 0.59375, 0.34375, 0.84375),
        *(0.15625, 0.65625, 0.40625, 0.90625, 0.28125, 0.78125, 0.03125, 0.53125),
    )
    failures += _wrong_points(FaureRsg(2), _VAN_DER_CORPUT_GRAY, second_of_two)
    failures += _wrong_points(
        FaureRsg(3),
        (1.0 / 3, 2.0 / 3, 7.0 / 9, 1.0 / 9, 4.0 / 9, 5.0 / 9, 8.0 / 9, 2.0 / 9),
        (1.0 / 3, 2.0 / 3, 1.0 / 9, 4.0 / 9, 7.0 / 9, 2.0 / 9, 5.0 / 9, 8.0 / 9),
        (1.0 / 3, 2.0 / 3, 4.0 / 9, 7.0 / 9, 1.0 / 9, 8.0 / 9, 2.0 / 9, 5.0 / 9),
    )
    assert not failures, "\n".join(failures)


def test_halton() -> None:
    failures = _wrong_sizes(HaltonRsg(PPMT_MAX_DIM, 0, False, False))
    modulo_two = (
        *(0.50000, 0.25000, 0.75000, 0.12500, 0.62500, 0.37500, 0.87500),
        *(0.06250, 0.56250, 0.31250, 0.81250, 0.18750, 0.68750, 0.43750, 0.93750),
        *(0.03125, 0.53125, 0.28125, 0.78125, 0.15625, 0.65625, 0.40625, 0.90625),
        *(0.09375, 0.59375, 0.34375, 0.84375, 0.21875, 0.71875, 0.46875, 0.96875),
    )
    failures += _wrong_points(HaltonRsg(1, 0, False, False), modulo_two)
    modulo_three = (
        *(1.0 / 3, 2.0 / 3),
        *(1.0 / 9, 4.0 / 9, 7.0 / 9, 2.0 / 9, 5.0 / 9, 8.0 / 9),
        *(1.0 / 27, 10.0 / 27, 19.0 / 27, 4.0 / 27, 13.0 / 27, 22.0 / 27),
        *(7.0 / 27, 16.0 / 27, 25.0 / 27, 2.0 / 27, 11.0 / 27, 20.0 / 27),
        *(5.0 / 27, 14.0 / 27, 23.0 / 27, 8.0 / 27, 17.0 / 27, 26.0 / 27),
    )
    failures += _wrong_points(HaltonRsg(2, 0, False, False), modulo_two, modulo_three)

    for dimension, base, cycles in ((0, 2, 4), (1, 3, 2)):
        for cycle, means in enumerate(_means(HaltonRsg(33, 0, False, False), base, cycles), 2):
            if not abs(means[dimension] - 0.5) <= 1.0e-15:
                failures.append(f"dimension {dimension} at the end of cycle {cycle}: mean {means[dimension]}")
    assert not failures, "\n".join(failures)


def _check_discrepancy(
    make: Callable[[int, int], UniformSequenceGenerator], discrepancies: Sequence[Sequence[float]]
) -> None:
    failures: list[str] = []
    for dimension, references in zip(_DIMENSIONS, discrepancies, strict=True):
        statistics = DiscrepancyStatistics(dimension)
        rsg = make(dimension, 123456)
        for j, expected in enumerate(references[:_DISCREPANCY_MEASURES], 10):
            while statistics.samples() < 2**j - 1:
                statistics.add([float(x) for x in sequence_parts(rsg.next_sequence())[0]])
            discrepancy = statistics.discrepancy()
            if not abs(discrepancy - expected) <= 1.0e-2 * discrepancy:
                failures.append(f"{dimension} dimensions, {2**j - 1} points: {discrepancy} instead of {expected}")
    assert not failures, "\n".join(failures)


def test_mersenne_twister_discrepancy() -> None:
    _check_discrepancy(RandomSequenceGenerator.from_seed, _MERSENNE_TWISTER)


def test_plain_halton_discrepancy() -> None:
    _check_discrepancy(lambda dim, seed: HaltonRsg(dim, seed, False, False), _PLAIN_HALTON)


def test_random_start_halton_discrepancy() -> None:
    _check_discrepancy(lambda dim, seed: HaltonRsg(dim, seed, True, False), _RANDOM_START_HALTON)


def test_random_shift_halton_discrepancy() -> None:
    _check_discrepancy(lambda dim, seed: HaltonRsg(dim, seed, False, True), _RANDOM_SHIFT_HALTON)


def test_random_start_random_shift_halton_discrepancy() -> None:
    _check_discrepancy(lambda dim, seed: HaltonRsg(dim, seed, True, True), _RANDOM_START_RANDOM_SHIFT_HALTON)


def test_jackel_sobol_discrepancy() -> None:
    _check_discrepancy(lambda dim, seed: SobolRsg(dim, seed, DirectionIntegers.Jaeckel), _JAECKEL)


def test_sobol_levitan_sobol_discrepancy() -> None:
    _check_discrepancy(lambda dim, seed: SobolRsg(dim, seed, DirectionIntegers.SobolLevitan), _SOBOL_LEVITAN)


def test_sobol_levitan_lemieux_sobol_discrepancy() -> None:
    _check_discrepancy(
        lambda dim, seed: SobolRsg(dim, seed, DirectionIntegers.SobolLevitanLemieux), _SOBOL_LEVITAN_LEMIEUX
    )


def test_unit_sobol_discrepancy() -> None:
    _check_discrepancy(lambda dim, seed: SobolRsg(dim, seed, DirectionIntegers.Unit), _UNIT)


def _check_skipping(
    make: Callable[[int, DirectionIntegers], SobolRsg | Burley2020SobolRsg],
    families: Sequence[DirectionIntegers],
    skips: Sequence[int],
) -> None:
    """Skipping leads to the same points as drawing."""
    failures: list[str] = []
    for family, dimension, skip in itertools.product(families, (1, 10, 100, 1000), skips):
        rsg1 = make(dimension, family)
        for _ in range(skip):
            rsg1.next_int32_sequence()
        rsg2 = make(dimension, family)
        rsg2.skip_to(skip)
        failures += [
            f"{family.name}, {dimension} dimensions, {skip} points skipped: point {m} differs"
            for m in range(100)
            if rsg1.next_int32_sequence() != rsg2.next_int32_sequence()
        ]
    assert not failures, "\n".join(failures)


def test_sobol_skipping() -> None:
    _check_skipping(
        lambda dimension, family: SobolRsg(dimension, 42, family),
        (
            DirectionIntegers.Unit,
            DirectionIntegers.Jaeckel,
            DirectionIntegers.SobolLevitan,
            DirectionIntegers.SobolLevitanLemieux,
        ),
        (0, 1, 42, 512, 100000),
    )


def test_sobol_burley_skipping() -> None:
    _check_skipping(
        lambda dimension, family: Burley2020SobolRsg(dimension, 42, family, 43),
        (DirectionIntegers.Jaeckel, DirectionIntegers.SobolLevitan, DirectionIntegers.SobolLevitanLemieux),
        (0, 1, 42, 512, 10000),
    )


def test_high_dimensional_integrals() -> None:
    """Integration test 1 for many dimensions, figure 9 of Sobol, Asotsky, Kreinin and Kucherenko,
    "Construction and Comparison of High-Dimensional Sobol' Generators".

    The errors of the first two generators are roughly those of the figure; the one with the scrambling of Burley
    is more than one order better.
    """

    def integrand(x: Array) -> float:
        return float(np.multiply.reduce(1.0 + 0.01 * (x - 0.5)))

    n = 30031
    failures: list[str] = []
    for dimension, limits in ((1000, (-3.0, -3.0, -4.5)), (2000, (-2.5, -2.5, -4.0)), (5000, (-2.0, -2.0, -4.0))):
        generators = (
            SobolRsg(dimension, 42, DirectionIntegers.Kuo, True),
            SobolRsg(dimension, 42, DirectionIntegers.Kuo, False),
            Burley2020SobolRsg(dimension, 42, DirectionIntegers.Kuo, 43),
        )
        for i, (rsg, limit) in enumerate(zip(generators, limits, strict=True), 1):
            integral = 0.0
            for _ in range(n):
                integral += integrand(rsg.next_sequence()) / n
            order = log10(math.fabs(integral - 1.0))
            if not order < limit:
                failures.append(f"{dimension} dimensions, generator {i}: order of the error {order}, limit {limit}")
    assert not failures, "\n".join(failures)


def test_burley2020_sobol_rsg_output_bounds() -> None:
    """With enough dimensions the scrambling sometimes gives zero, which must not lead to 0.0."""
    rsg = Burley2020SobolRsg(1551, 42, DirectionIntegers.JoeKuoD7, 43)
    failures: list[str] = []
    for i in range(100000):
        x = rsg.next_sequence()
        if not (x.min() > 0.0 and x.max() < 1.0):
            failures.append(f"sample {i}: from {x.min()} to {x.max()}")
    assert not failures, "\n".join(failures)
