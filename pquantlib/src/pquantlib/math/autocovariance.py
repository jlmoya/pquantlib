"""Convolutions, auto-covariances and auto-correlations of a sequence, by Fourier transform.

# C++ parity: ql/math/autocovariance.hpp.
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib import qassert
from pquantlib.math.fast_fourier_transform import FastFourierTransform
from pquantlib.math.ieee import divide


def convolutions(data: Sequence[float], max_lag: int) -> list[float]:
    """``x[0]*x[n] + x[1]*x[n+1] + ...`` for ``n`` from 0 to ``max_lag``."""
    qassert.require(max_lag < len(data), "maxLag must be less than data size")
    ft = _double_ft(data)
    w = 1.0 / len(ft)
    return [z.real * w for z in ft[: max_lag + 1]]


def autocovariances(data: Sequence[float], max_lag: int) -> list[float]:
    """Unbiased auto-covariances of numbers whose mean is zero."""
    qassert.require(max_lag < len(data), "number of covariances must be less than data size")
    ft = _double_ft(data)
    w1 = 1.0 / len(ft)
    return [z.real * w1 / (len(data) - k) for k, z in enumerate(ft[: max_lag + 1])]


def autocorrelations(data: Sequence[float], max_lag: int) -> list[float]:
    """Unbiased auto-correlations of numbers whose mean is zero. The first is the unbiased variance."""
    n = len(data)
    qassert.require(max_lag < n, "number of correlations must be less than data size")
    ft = _double_ft(data)
    w1 = 1.0 / len(ft)
    variance = ft[0].real * w1 / n
    result = [divide(variance * n, n - 1.0)]
    result += [divide(ft[k].real * w1, variance * (n - k)) for k in range(1, max_lag + 1)]
    return result


def remove_mean(data: Sequence[float]) -> tuple[float, list[float]]:
    """The mean, and the numbers without it.

    # C++ parity: ``detail::remove_mean``. The overloads of C++ that take data
    # with a mean call it first and return the mean.
    """
    mean = 0.0
    for n, x in enumerate(data, start=1):
        mean = (mean * (n - 1) + x) / n
    return mean, [x - mean for x in data]


def _double_ft(data: Sequence[float]) -> list[complex]:
    """Fourier transform of the squared absolute values of the Fourier transform.

    # C++ parity: ``detail::double_ft``.
    """
    fft = FastFourierTransform(FastFourierTransform.min_order(len(data)) + 1)
    return fft.transform([z.real * z.real + z.imag * z.imag for z in fft.transform(data)])


__all__ = ["autocorrelations", "autocovariances", "convolutions", "remove_mean"]
