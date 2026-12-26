"""Risk measures of normal samples.

# C++ parity: test-suite/riskstats.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.math.closeness import close
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg
from pquantlib.math.statistics.gaussian_statistics import GenericGaussianStatistics, StatsHolder
from pquantlib.math.statistics.incremental_statistics import IncrementalStatistics
from pquantlib.math.statistics.risk_statistics import RiskStatistics

from ._tools import Failures


class _IncrementalGaussianStatistics(GenericGaussianStatistics, IncrementalStatistics):
    """``GenericGaussianStatistics<IncrementalStatistics>``"""


class _GaussianStatsHolder(GenericGaussianStatistics, StatsHolder):
    """``GenericGaussianStatistics<StatsHolder>``"""


def _limit(expected: float, relative: float, at_zero: float) -> float:
    return at_zero if expected == 0.0 else abs(expected) * relative


def _check(
    failures: Failures,
    igs: _IncrementalGaussianStatistics,
    s: RiskStatistics,
    average: float,
    sigma: float,
    uniforms: list[float],
) -> None:
    n = len(uniforms)
    normal = NormalDistribution(average, sigma)
    cumulative = CumulativeNormalDistribution(average, sigma)
    inverse = InverseCumulativeNormal(average, sigma)
    data = [inverse(u) for u in uniforms]

    igs.add_sequence(data, [1.0] * n)
    s.add_sequence(data, [1.0] * n)

    def within(name: str, expected: float, tolerance: float, *calculated: float) -> None:
        for i, value in enumerate(calculated):
            failures.within(value, expected, tolerance, f"N({average}, {sigma})", name, i)

    failures.expect(igs.samples() == n and s.samples() == n, "samples", igs.samples(), s.samples())
    within("sum of weights", float(n), 1e-10, igs.weight_sum(), s.weight_sum())
    within("minimum", min(data), 1e-12, igs.min(), s.min())
    within("maximum", max(data), 1e-12, igs.max(), s.max())
    within("mean", average, _limit(average, 1.0e-13, 1.0e-13), igs.mean(), s.mean())
    within("variance", sigma * sigma, sigma * sigma * 1.0e-1, igs.variance(), s.variance())
    within("standard deviation", sigma, sigma * 1.0e-1, igs.standard_deviation(), s.standard_deviation())
    within("skewness", 0.0, 1.0e-4, igs.skewness(), s.skewness())
    within("kurtosis", 0.0, 1.0e-1, igs.kurtosis(), s.kurtosis())
    within(
        "percentile",
        average,
        _limit(average, 1.0e-3, 1.0e-3),
        igs.gaussian_percentile(0.5),
        s.gaussian_percentile(0.5),
        s.percentile(0.5),
    )

    upper_tail, lower_tail = average + 2.0 * sigma, average - 2.0 * sigma
    two_sigma = cumulative(upper_tail)
    expected = max(upper_tail, 0.0)
    within(
        "potential upside",
        expected,
        _limit(expected, 1.0e-3, 1.0e-3),
        igs.gaussian_potential_upside(two_sigma),
        s.gaussian_potential_upside(two_sigma),
        s.potential_upside(two_sigma),
    )

    # just to check that GaussianStatistics<StatsHolder> does work
    holder = _GaussianStatsHolder(s.mean(), s.standard_deviation())
    expected = s.gaussian_potential_upside(two_sigma)
    calculated = holder.gaussian_potential_upside(two_sigma)
    failures.expect(close(calculated, expected), "StatsHolder", calculated, expected)

    expected = -min(lower_tail, 0.0)
    within(
        "value-at-risk",
        expected,
        _limit(expected, 1.0e-3, 1.0e-3),
        igs.gaussian_value_at_risk(two_sigma),
        s.gaussian_value_at_risk(two_sigma),
        s.value_at_risk(two_sigma),
    )

    if average > 0.0 and sigma < average:
        return  # no data will miss the targets

    expected = -min(average - sigma * sigma * normal(lower_tail) / (1.0 - two_sigma), 0.0)
    within(
        "expected shortfall",
        expected,
        _limit(expected, 1.0e-2, 1.0e-4),
        igs.gaussian_expected_shortfall(two_sigma),
        s.gaussian_expected_shortfall(two_sigma),
        s.expected_shortfall(two_sigma),
    )
    within(
        "shortfall",
        0.5,
        0.5e-3,
        igs.gaussian_shortfall(average),
        s.gaussian_shortfall(average),
        s.shortfall(average),
    )
    expected = sigma / math.sqrt(2.0 * math.pi) * 2.0
    within(
        "average shortfall",
        expected,
        expected * 1.0e-3,
        igs.gaussian_average_shortfall(average),
        s.gaussian_average_shortfall(average),
        s.average_shortfall(average),
    )
    within(
        "regret",
        sigma * sigma,
        sigma * sigma * 1.0e-1,
        igs.gaussian_regret(average),
        s.gaussian_regret(average),
        s.regret(average),
    )

    expected = s.downside_variance()
    downside = (igs.downside_variance(), igs.gaussian_downside_variance())
    within("downside variance", expected, _limit(expected, 1.0e-3, 1.0e-3), *downside)
    if average == 0.0:
        within(
            "downside variance around zero",
            sigma * sigma,
            sigma * sigma * 1.0e-3,
            *downside,
            s.downside_variance(),
            s.gaussian_downside_variance(),
        )


def test_results() -> None:
    n = 2**16 - 1
    uniforms: list[float] = SobolRsg(1).next_sequences(n)[:, 0].tolist()
    igs = _IncrementalGaussianStatistics()
    s = RiskStatistics()
    failures = Failures()
    for average in (-100.0, -1.0, 0.0, 1.0, 100.0):
        for sigma in (0.1, 1.0, 100.0):
            _check(failures, igs, s, average, sigma, uniforms)
            igs.reset()
            s.reset()
    failures.check()
