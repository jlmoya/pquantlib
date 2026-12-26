"""Statistics of numbers and of sequences, and their convergence.

# C++ parity: test-suite/stats.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.math.closeness import close_enough
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.randomnumbers.inverse_cumulative_rng import InverseCumulativeRng
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.statistics.convergence_statistics import ConvergenceStatistics
from pquantlib.math.statistics.incremental_statistics import IncrementalStatistics
from pquantlib.math.statistics.sequence_statistics import SequenceStatistics, SequenceStatisticsInc
from pquantlib.math.statistics.statistics import Statistics

_DATA = (3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0, 6.0, 4.0, 7.0)
_WEIGHTS = (1.0,) * 10

_MEAN = 4.3
_VARIANCE = 2.23333333333
_STANDARD_DEVIATION = 1.4944341181
_SKEWNESS = 0.359543071407
_KURTOSIS = -0.151799637209


@pytest.mark.parametrize("statistics_type", [IncrementalStatistics, Statistics])
def test_statistics(statistics_type: type[IncrementalStatistics | Statistics]) -> None:
    s = statistics_type()
    for value, weight in zip(_DATA, _WEIGHTS, strict=True):
        s.add(value, weight)

    assert s.samples() == len(_DATA)
    assert s.weight_sum() == 10.0
    assert s.min() == 2.0
    assert s.max() == 7.0
    failures = [
        f"{name}: {calculated} instead of {expected}"
        for name, calculated, expected in (
            ("mean", s.mean(), _MEAN),
            ("variance", s.variance(), _VARIANCE),
            ("standard deviation", s.standard_deviation(), _STANDARD_DEVIATION),
            ("skewness", s.skewness(), _SKEWNESS),
            ("kurtosis", s.kurtosis(), _KURTOSIS),
        )
        if not abs(calculated - expected) <= 1.0e-9
    ]
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("statistics_type", [SequenceStatisticsInc, SequenceStatistics])
def test_sequence_statistics(statistics_type: type[SequenceStatisticsInc | SequenceStatistics]) -> None:
    dimension = 5
    s = statistics_type(dimension)
    for value, weight in zip(_DATA, _WEIGHTS, strict=True):
        s.add([value] * dimension, weight)

    assert s.samples() == len(_DATA)
    assert s.weight_sum() == 10.0
    assert s.min() == [2.0] * dimension
    assert s.max() == [7.0] * dimension
    failures: list[str] = []
    for name, calculated, expected in (
        ("mean", s.mean(), _MEAN),
        ("variance", s.variance(), _VARIANCE),
        ("standard deviation", s.standard_deviation(), _STANDARD_DEVIATION),
        ("skewness", s.skewness(), _SKEWNESS),
        ("kurtosis", s.kurtosis(), _KURTOSIS),
    ):
        assert len(calculated) == dimension
        if not all(abs(x - expected) <= 1.0e-9 for x in calculated):
            failures.append(f"{name}: {calculated} instead of {expected}")
    assert not failures, "\n".join(failures)


class _IncrementalConvergence(ConvergenceStatistics, IncrementalStatistics):
    """C++ ``ConvergenceStatistics<IncrementalStatistics>``."""


class _Convergence(ConvergenceStatistics, Statistics):
    """C++ ``ConvergenceStatistics<Statistics>``."""


@pytest.mark.parametrize("statistics_type", [_IncrementalConvergence, _Convergence])
def test_convergence_statistics(statistics_type: type[_IncrementalConvergence | _Convergence]) -> None:
    s = statistics_type()
    for value in range(1, 9):
        s.add(float(value))
    table = s.convergence_table()
    assert len(table) == 3
    assert abs(table[-1][1] - 4.0) <= 1.0e-9
    assert table[-1][0] == 7

    s.reset()
    for value in range(1, 5):
        s.add(float(value))
    table = s.convergence_table()
    assert len(table) == 2
    assert abs(table[-1][1] - 2.0) <= 1.0e-9
    assert table[-1][0] == 3


def test_incremental_statistics() -> None:
    """The results of the implementation before QuantLib 1.7, and a sample where that one was not stable."""
    rng = MersenneTwisterUniformRng(42)
    s = IncrementalStatistics()
    for _ in range(500000):
        x = 2.0 * (rng.next_real() - 0.5) * 1234.0
        s.add(x, rng.next_real())

    assert s.samples() == 500000
    failures = [
        f"{name}: {calculated:.16e} instead of {expected}"
        for name, calculated, expected in (
            ("weight sum", s.weight_sum(), 2.5003623600676749e05),
            ("mean", s.mean(), 4.9122325964293845e-01),
            ("variance", s.variance(), 5.0706503959683329e05),
            ("standard deviation", s.standard_deviation(), 7.1208499464378076e02),
            ("error estimate", s.error_estimate(), 1.0070402569876076e00),
            ("skewness", s.skewness(), -1.7360169326720038e-03),
            ("kurtosis", s.kurtosis(), -1.1990742562085395e00),
            ("min", s.min(), -1.2339945045639761e03),
            ("max", s.max(), 1.2339958308008499e03),
            ("downside variance", s.downside_variance(), 5.0786776146975247e05),
            ("downside deviation", s.downside_deviation(), 7.1264841364431061e02),
        )
        if not close_enough(calculated, expected)
    ]

    gaussian = InverseCumulativeRng(rng, InverseCumulativeNormal())
    s2 = IncrementalStatistics()
    for _ in range(500000):
        s2.add(gaussian.next().value * 1e-1 + 1e8, 1.0)
    if not abs(s2.variance() - 1e-2) <= 1e-5:
        failures.append(f"variance {s2.variance()} instead of {1e-2}")
    assert not failures, "\n".join(failures)
