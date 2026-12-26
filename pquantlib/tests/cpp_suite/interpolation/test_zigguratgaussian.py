"""The Gaussian generator with the ziggurat method.

# C++ parity: test-suite/zigguratgaussian.cpp (v1.44.1).

``testWedgeDrawIsAccepted`` is in ``tests/math/randomnumbers/test_ziggurat_gaussian_rng.py``.
"""

from __future__ import annotations

from pquantlib.math.randomnumbers.xoshiro256_starstar import Xoshiro256StarStarUniformRng
from pquantlib.math.randomnumbers.ziggurat_gaussian_rng import ZigguratGaussianRng
from pquantlib.math.statistics.incremental_statistics import IncrementalStatistics


def test_statistics_of_next_real() -> None:
    rng = ZigguratGaussianRng(Xoshiro256StarStarUniformRng(42))
    statistics = IncrementalStatistics()
    for _ in range(10_000_000):
        statistics.add(rng.next().value)

    failures = [
        f"{name}: {value} is not close to {expected}"
        for name, value, expected, limit in (
            ("mean", statistics.mean(), 0.0, 0.001),
            ("variance", statistics.variance(), 1.0, 0.005),
            ("skewness", statistics.skewness(), 0.0, 0.001),
            ("kurtosis", statistics.kurtosis(), 0.0, 0.03),
        )
        if not abs(value - expected) <= limit
    ]
    assert not failures, "\n".join(failures)
