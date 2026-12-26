"""The kernel of fractional integrals as a sum of exponentials.

# C++ parity: ql/math/ode/fractionalkernelapproximation.hpp (v1.44.1).
"""

from __future__ import annotations

import math

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array


def _expm1_over_x(y: float) -> float:
    """# C++ parity: ``detail::expm1OverX`` (fractionalkernelapproximation.hpp:38-42)."""
    if abs(y) < 1e-8:
        return 1.0 + 0.5 * y
    return ieee.expm1(y) / y


def _fractional_kernel_norm(b: float) -> float:
    """``1 / (b * Gamma(1 - b) * Gamma(b))``, which is ``sin(pi b) / (pi b)``.

    # C++ parity: ``detail::fractionalKernelNorm`` (fractionalkernelapproximation.hpp:49-55).
    """
    y = math.pi * b
    if abs(y) < 1e-8:
        return 1.0 - y * y / 6.0
    return ieee.sin(y) / y


class FractionalKernelApproximation:
    """``t^(alpha - 1) / Gamma(alpha)`` for ``0 < alpha <= 1`` as a sum of ``n`` terms ``c_i exp(-x_i t)``.

    # C++ parity: ``class FractionalKernelApproximation`` (fractionalkernelapproximation.hpp:98-188).

    The kernel is a mixture of exponentials. Its measure is cut into ``n`` intervals, and each becomes one term with the
    mass and the mean of the interval. The first interval starts at 0, so for ``alpha = 1`` it gets all of the mass and the
    sum is the constant kernel. Weights and rates are never negative.
    See E. Abi Jaber, Lifting the Heston model, Quantitative Finance 19(12), 1995-2013 (2019), and E. Abi Jaber and
    O. El Euch, Multifactor approximation of rough volatility models, SIAM Journal on Financial Mathematics 10(2),
    309-349 (2019).
    """

    __slots__ = ("_c", "_x")

    def __init__(self, alpha: float, n: int, t_max: float) -> None:
        qassert.require(t_max > 0.0, f"tMax ({t_max:g}) must be positive")
        qassert.require(n > 0, "at least one factor required")
        # The error falls with n only if both ends of the partition move outwards. The exponents are empirical.
        eta_lo = 1.0 / (ieee.sqrt(float(n)) * t_max)
        eta_hi = 4.0 * ieee.power(float(n), 2.5) / t_max

        qassert.require(0.0 < alpha <= 1.0, f"fractional order alpha ({alpha:g}) must be in (0, 1]")
        qassert.require(
            eta_lo > 0.0 and eta_hi >= eta_lo,
            f"partition endpoints ({eta_lo:g}, {eta_hi:g}) must satisfy 0 < etaLo <= etaHi",
        )

        b = 1.0 - alpha
        norm = _fractional_kernel_norm(b)
        # A single term has to hold the whole mass up to the fast end.
        eta = eta_hi if n == 1 else eta_lo
        weights = [ieee.power(eta, b) * norm]
        rates = [b / (1.0 + b) * eta]

        if n > 1:
            step = ieee.log(eta_hi / eta_lo) / (n - 1)
            ratio = ieee.exp(step)
            # The differences of the powers at the ends of an interval would cancel for alpha near 1.
            weight_factor = ieee.expm1(b * step) * norm
            rate_factor = _expm1_over_x((1.0 + b) * step) / _expm1_over_x(b * step)
            for _ in range(1, n):
                weights.append(ieee.power(eta, b) * weight_factor)
                rates.append(eta * rate_factor)
                eta *= ratio

        self._c: Array = np.array(weights, dtype=np.float64)
        self._x: Array = np.array(rates, dtype=np.float64)

    def weights(self) -> Array:
        """The weights ``c_i``."""
        return self._c

    def rates(self) -> Array:
        """The rates ``x_i``, in increasing order."""
        return self._x

    def size(self) -> int:
        return int(self._c.size)

    def __call__(self, t: float) -> float:
        value = 0.0
        for c, x in zip(self._c.tolist(), self._x.tolist(), strict=True):
            value += c * ieee.exp(-x * t)
        return value


__all__ = ["FractionalKernelApproximation"]
