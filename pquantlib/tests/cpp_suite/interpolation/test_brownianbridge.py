"""Brownian bridges: their variates, and paths with and without them.

# C++ parity: test-suite/brownianbridge.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.matrix import Matrix
from pquantlib.math.randomnumbers.inverse_cumulative_rsg import InverseCumulativeRsg
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg
from pquantlib.math.statistics.sequence_statistics import SequenceStatistics
from pquantlib.methods.montecarlo.brownian_bridge import BrownianBridge
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.time_grid import TimeGrid

from ..utilities import flat_rate, flat_vol


def _max_difference(
    tag: str, calculated: Sequence[float] | Matrix, expected: Sequence[float] | Matrix, limit: float
) -> list[str]:
    difference = float(np.max(np.abs(np.asarray(calculated) - np.asarray(expected))))
    if difference <= limit:
        return []
    return [f"{tag}: maximum error {difference}\n  calculated: {calculated}\n  expected: {expected}"]


def _max_relative_difference(
    tag: str, calculated: Sequence[float] | Matrix, expected: Sequence[float] | Matrix, limit: float
) -> list[str]:
    reference = np.asarray(expected)
    difference = float(np.max(np.abs((np.asarray(calculated) - reference) / reference)))
    if difference <= limit:
        return []
    return [f"{tag}: maximum relative error {difference}\n  calculated: {calculated}\n  expected: {expected}"]


def test_variates() -> None:
    times = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0)
    n = len(times)
    generator = InverseCumulativeRsg(SobolRsg(n, 42), InverseCumulativeNormal())
    bridge = BrownianBridge.from_times(times)
    # the square roots of the time steps
    roots = [math.sqrt(times[0]), *(math.sqrt(times[j] - times[j - 1]) for j in range(1, n))]

    stats1 = SequenceStatistics(n)
    stats2 = SequenceStatistics(n)
    for _ in range(262143):
        variates = bridge.transform(generator.next_sequence().value).tolist()
        stats1.add(variates)
        path = [variates[0] * roots[0]]
        for j in range(1, n):
            path.append(path[j - 1] + variates[j] * roots[j])
        stats2.add(path)

    mean_tolerance = 1.0e-16
    # normalized single variates
    failures = _max_difference("means of the variates", stats1.mean(), [0.0] * n, mean_tolerance)
    failures += _max_difference("covariance of the variates", stats1.covariance(), np.identity(n), 2.5e-4)
    # denormalized sums along the path
    expected_covariance = np.array([[min(s, t) for t in times] for s in times])
    failures += _max_difference("means of the path", stats2.mean(), [0.0] * n, mean_tolerance)
    failures += _max_difference("covariance of the path", stats2.covariance(), expected_covariance, 6.0e-4)
    assert not failures, "\n".join(failures)


def test_path_generation() -> None:
    """Paths of a Black-Scholes process have the same means and covariances with a bridge."""
    times = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0, 7.0, 9.0, 10.0)
    grid = TimeGrid.with_mandatory(times)
    n = len(times)
    gsg = InverseCumulativeRsg(SobolRsg(n, 42), InverseCumulativeNormal())
    today = ObservableSettings().evaluation_date_or_today()
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=flat_rate(0.03, Actual365Fixed(), today),
        risk_free_ts=flat_rate(0.06, Actual365Fixed(), today),
        black_vol_ts=flat_vol(0.20, Actual365Fixed(), today),
    )
    generator1 = PathGenerator.with_time_grid(process, grid, gsg, False)
    generator2 = PathGenerator.with_time_grid(process, grid, gsg, True)

    stats1 = SequenceStatistics(n)
    stats2 = SequenceStatistics(n)
    for _ in range(131071):
        stats1.add(generator1.next().value.values[1:].tolist())
        stats2.add(generator2.next().value.values[1:].tolist())

    failures = _max_relative_difference("means", stats2.mean(), stats1.mean(), 3.0e-5)
    failures += _max_relative_difference("covariance", stats2.covariance(), stats1.covariance(), 3.0e-3)
    assert not failures, "\n".join(failures)
