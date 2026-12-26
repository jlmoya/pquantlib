"""SquareRootProcessRNDCalculator — transition density of a CIR/Heston variance.

# C++ parity: ql/methods/finitedifferences/utilities/squarerootprocessrndcalculator.{hpp,cpp}.

The transition law of ``dv = kappa(theta - v)dt + sigma sqrt(v) dW`` is a
scaled non-central chi-square: with ``d = 4 kappa / sigma^2``,
``df = d theta``, ``e = exp(-kappa t)``, ``k = d/(1-e)`` and
``ncp = k v0 e``, the variable ``k v`` is ``chi^2(df, ncp)``.

The stationary law is a Gamma with shape ``df/2`` and rate ``df/(2 theta)``.

C++ calls Boost's ``non_central_chi_squared_distribution`` and
``gamma_p``/``gamma_p_inv`` directly, *not* QuantLib's own
``NonCentralCumulativeChiSquareDistribution`` (which is a truncated series
with a 1e-12 *absolute* stopping rule and is therefore useless in the tail —
see the note in
``pquantlib.math.distributions.non_central_chi_square_distribution``).
"""

from __future__ import annotations

from typing import final

from pquantlib.math import ieee
from pquantlib.math.distributions.boost_gamma import gamma_p, gamma_p_inv, lgamma
from pquantlib.math.distributions.boost_non_central_chi_squared import (
    BoostNonCentralChiSquared,
)
from pquantlib.math.ieee import power
from pquantlib.methods.finitedifferences.utilities.risk_neutral_density_calculator import (
    RiskNeutralDensityCalculator,
)


@final
class SquareRootProcessRNDCalculator(RiskNeutralDensityCalculator):
    """Transition + stationary density of a square-root (CIR) process.

    # C++ parity: ``class SquareRootProcessRNDCalculator :
    # public RiskNeutralDensityCalculator``.
    """

    __slots__ = ("_d", "_df", "_kappa", "_theta", "_v0")

    def __init__(self, v0: float, kappa: float, theta: float, sigma: float) -> None:
        self._v0: float = v0
        self._kappa: float = kappa
        self._theta: float = theta
        # QuantLib v1.44.1 squarerootprocessrndcalculator.cpp:28-40 leaves validation to Boost.
        self._d: float = ieee.divide(4.0 * kappa, sigma * sigma)
        self._df: float = self._d * theta

    def _params(self, t: float) -> tuple[float, float]:
        """``(k, ncp)`` — the scale and non-centrality at horizon ``t``."""
        e = ieee.exp(-self._kappa * t)
        k = ieee.divide(self._d, 1.0 - e)
        return k, k * self._v0 * e

    def pdf(self, v: float, t: float, /) -> float:
        """# C++ parity: ``pdf`` — ``boost::math::pdf(dist, v*k) * k``."""
        k, ncp = self._params(t)
        return BoostNonCentralChiSquared(self._df, ncp).pdf(v * k) * k

    def cdf(self, v: float, t: float, /) -> float:
        """# C++ parity: ``cdf`` — ``boost::math::cdf(dist, v*k)``."""
        k, ncp = self._params(t)
        return BoostNonCentralChiSquared(self._df, ncp).cdf(v * k)

    def invcdf(self, q: float, t: float, /) -> float:
        """# C++ parity: ``invcdf`` — ``boost::math::quantile(dist, q) / k``."""
        k, ncp = self._params(t)
        return BoostNonCentralChiSquared(self._df, ncp).quantile(q) / k

    def stationary_pdf(self, v: float) -> float:
        """# C++ parity: ``stationary_pdf`` — Gamma(alpha=df/2, beta=alpha/theta)."""
        alpha = 0.5 * self._df
        beta = alpha / self._theta
        # for a large alpha the first power overflows and C++ returns NaN or infinity
        return power(beta, alpha) * power(v, alpha - 1.0) * ieee.exp(-beta * v - lgamma(alpha))

    def stationary_cdf(self, v: float) -> float:
        """# C++ parity: ``stationary_cdf`` — ``boost::math::gamma_p(alpha, beta*v)``."""
        alpha = 0.5 * self._df
        beta = alpha / self._theta
        return gamma_p(alpha, beta * v)

    def stationary_invcdf(self, q: float) -> float:
        """# C++ parity: ``stationary_invcdf`` — ``gamma_p_inv(alpha, q)/beta``."""
        alpha = 0.5 * self._df
        beta = alpha / self._theta
        return gamma_p_inv(alpha, q) / beta


__all__ = ["SquareRootProcessRNDCalculator"]
