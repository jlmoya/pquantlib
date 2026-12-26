"""Convolutions, auto-covariances and auto-correlations.

# C++ parity: test-suite/autocovariances.cpp (v1.44.1). The overloads of C++ that take numbers with a mean
# are ``remove_mean`` followed by the function for centered numbers.
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib.math.autocovariance import autocorrelations, autocovariances, convolutions, remove_mean

_X = [1.0 + i for i in range(10)]


def _square_distance(calculated: Sequence[float], expected: Sequence[float]) -> float:
    return sum((c - e) * (c - e) for c, e in zip(calculated, expected, strict=True))


def test_convolutions() -> None:
    calculated = convolutions(_X, 5)
    assert _square_distance(calculated, [385, 330, 276, 224, 175, 130]) <= 1.0e-6, calculated


def test_auto_covariances() -> None:
    mean, centered = remove_mean(_X)
    calculated = autocovariances(centered, 5)
    assert abs(mean - 5.5) <= 1.0e-6
    assert _square_distance(calculated, [8.25, 6.416667, 4.25, 1.75, -1.08333, -4.25]) <= 1.0e-6, calculated


def test_auto_correlations() -> None:
    mean, centered = remove_mean(_X)
    calculated = autocorrelations(centered, 5)
    expected = [9.166667, 0.77777778, 0.51515152, 0.21212121, -0.13131313, -0.51515152]
    assert abs(mean - 5.5) <= 1.0e-6
    assert _square_distance(calculated, expected) <= 1.0e-6, calculated
    assert _square_distance(centered, [-4.5 + i for i in range(10)]) <= 1.0e-6, centered
