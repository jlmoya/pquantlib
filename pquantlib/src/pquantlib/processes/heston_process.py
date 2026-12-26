"""HestonProcess — square-root stochastic-volatility (Heston) process.

# C++ parity: ql/processes/hestonprocess.{hpp,cpp}.

The process describes a spot S and its variance V jointly::

    dS(t) = (r - q) * S * dt + sqrt(V) * S * dW_1
    dV(t) = kappa * (theta - V) * dt + sigma * sqrt(V) * dW_2
    dW_1 dW_2 = rho * dt

``drift`` and ``diffusion`` are those of ``ln(S)``, and ``apply`` goes back to S. The diffusion matrix is
the lower triangular root of the correlation matrix, times the volatilities::

    diffusion = [ sqrt(V),                 0                          ]
                [ rho * sigma * sqrt(V),   sqrt(1-rho^2) * sigma * sqrt(V) ]

``Handle<Quote>`` and ``Handle<YieldTermStructure>`` are direct references here, as in the other processes.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from enum import IntEnum
from functools import lru_cache
from typing import Final, NamedTuple

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.distributions.boost_non_central_chi_squared import (
    BoostNonCentralChiSquared,
)
from pquantlib.math.distributions.chi_square_distribution import (
    InverseNonCentralCumulativeChiSquareDistribution,
)
from pquantlib.math.distributions.cumulative_normal_distribution import (
    CumulativeNormalDistribution,
)
from pquantlib.math.distributions.inverse_cumulative_normal import (
    InverseCumulativeNormal,
)
from pquantlib.math.ieee import exp, sqrt
from pquantlib.math.integrals.exponential_integrals import si as sine_integral
from pquantlib.math.integrals.gaussian_quadrature import GaussLaguerreIntegration
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.math.integrals.segment import SegmentIntegral
from pquantlib.math.modified_bessel import modified_bessel_i
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.processes.euler_discretization import EulerDiscretization
from pquantlib.processes.stochastic_process import StochasticProcess
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.time_grid import TimeGrid

_M_2_PI: Final[float] = 2.0 / math.pi
# C++ passes Null<Size>() as the most evaluations of an integral: there is no limit.
_NO_LIMIT: Final[int] = 2147483647


class Discretization(IntEnum):
    """The schemes of :meth:`HestonProcess.evolve`.

    # C++ parity: ``HestonProcess::Discretization`` (hestonprocess.hpp:56-66).

    ``QuadraticExponentialMartingale`` is the default of the constructor.
    """

    PartialTruncation = 0
    FullTruncation = 1
    Reflection = 2
    NonCentralChiSquareVariance = 3
    QuadraticExponential = 4
    QuadraticExponentialMartingale = 5
    BroadieKayaExactSchemeLobatto = 6
    BroadieKayaExactSchemeLaguerre = 7
    BroadieKayaExactSchemeTrapezoidal = 8


_QUADRATIC_EXPONENTIAL: Final = (
    Discretization.QuadraticExponential,
    Discretization.QuadraticExponentialMartingale,
)
_EXACT_SCHEMES: Final = (
    Discretization.BroadieKayaExactSchemeLobatto,
    Discretization.BroadieKayaExactSchemeTrapezoidal,
    Discretization.BroadieKayaExactSchemeLaguerre,
)


@lru_cache(maxsize=1)
def _gauss_laguerre() -> GaussLaguerreIntegration:
    return GaussLaguerreIntegration(128)


class _IntegratedVariance:
    """The integral of the variance over a step, given the variance at both ends of the step.

    # C++ parity: the functions of the anonymous namespace of hestonprocess.cpp, see M. Broadie and
    # O. Kaya, Exact Simulation of Stochastic Volatility and other Affine Jump Diffusion Processes.

    The solver and the outer integral ask for the characteristic function at the same points again and
    again, so its values are kept.
    """

    __slots__ = ("_dt", "_nu_0", "_nu_t", "_phi", "_process")

    def __init__(self, process: HestonProcess, nu_0: float, nu_t: float, dt: float) -> None:
        self._process: HestonProcess = process
        self._nu_0: float = nu_0
        self._nu_t: float = nu_t
        self._dt: float = dt
        self._phi: Callable[[complex], complex] = lru_cache(maxsize=None)(self._characteristic_function)

    def _characteristic_function(self, a: complex) -> complex:
        """Formula 13 of Broadie and Kaya in the form of R. Lord, which needs no branch correction."""
        kappa = self._process.kappa
        sigma2 = self._process.sigma * self._process.sigma
        dt = self._dt
        nu_0 = self._nu_0
        nu_t = self._nu_t

        ga = cmath.sqrt(kappa * kappa - 2 * sigma2 * a * 1j)
        nu = 0.5 * (4 * self._process.theta * kappa / sigma2) - 1
        decay = cmath.exp(-ga * dt)
        half_decay = cmath.exp(-0.5 * ga * dt)
        real_decay = ieee.exp(-kappa * dt)

        z = ga * half_decay / (1.0 - decay)
        log_z = -0.5 * ga * dt + cmath.log(ga / (1.0 - decay))
        alpha = 4.0 * ga * half_decay / (sigma2 * (1.0 - decay))
        beta = 4.0 * kappa * ieee.exp(-0.5 * kappa * dt) / (sigma2 * (1.0 - real_decay))

        if nu_t > 1e-8:
            root = ieee.sqrt(nu_0 * nu_t)
            ratio = modified_bessel_i(nu, root * alpha) / modified_bessel_i(nu, root * beta)
        else:
            ratio = (alpha / beta) ** nu

        return (
            ga
            * cmath.exp(-0.5 * (ga - kappa) * dt)
            * (1 - real_decay)
            / (kappa * (1.0 - decay))
            * cmath.exp(
                (nu_0 + nu_t)
                / sigma2
                * (
                    kappa * (1.0 + real_decay) / (1.0 - real_decay)
                    - ga * (1.0 + decay) / (1.0 - decay)
                )
            )
            * cmath.exp(nu * log_z)
            / z**nu
            * ratio
        )

    def _ch(self, x: float, u: float) -> float:
        """The integrand of the distribution function."""
        return _M_2_PI * ieee.sin(u * x) / u * self._phi(complex(u)).real

    def density(self, y: float) -> float:
        """Density of the integral at ``y``."""
        return _gauss_laguerre()(
            lambda u: _M_2_PI * ieee.cos(u * y) * self._phi(complex(u)).real
        )

    def cornish_fisher_eps(self, eps: float) -> float:
        """Estimate of the point that the integral exceeds with probability ``eps``.

        The moments are finite differences of the moment generating function. Rounding decides on
        several digits of the fourth one, in C++ too.
        """
        d = 1e-2
        p2 = self._phi(complex(0.0, -2 * d)).real
        p1 = self._phi(complex(0.0, -d)).real
        p0 = self._phi(complex(0.0, 0.0)).real
        pm1 = self._phi(complex(0.0, d)).real
        pm2 = self._phi(complex(0.0, 2 * d)).real

        avg = (pm2 - 8 * pm1 + 8 * p1 - p2) / (12 * d)
        m2 = (-pm2 + 16 * pm1 - 30 * p0 + 16 * p1 - p2) / (12 * d * d)
        var = m2 - avg * avg
        std_dev = sqrt(var)

        m3 = (-0.5 * pm2 + pm1 - p1 + 0.5 * p2) / (d * d * d)
        skew = (m3 - 3 * var * avg - avg * avg * avg) / (var * std_dev)

        m4 = (pm2 - 4 * pm1 + 6 * p0 - 4 * p1 + p2) / (d * d * d * d)
        kurt = (m4 - 4 * m3 * avg + 6 * m2 * avg * avg - 3 * avg * avg * avg * avg) / (var * var)

        q = InverseCumulativeNormal()(1 - eps)
        w = (
            q
            + (q * q - 1) / 6 * skew
            + (q * q * q - 3 * q) / 24 * (kurt - 3)
            - (2 * q * q * q - 5 * q) / 36 * skew * skew
        )
        return avg + w * std_dev

    def cdf(self, x: float, scheme: Discretization) -> float:
        """Probability that the integral is below ``x``, with the integration of the scheme."""
        eps = 1e-4

        if scheme == Discretization.BroadieKayaExactSchemeTrapezoidal:
            h = 0.05
            si = sine_integral(0.5 * h * x)
            s = _M_2_PI * si
            j = 0
            while True:
                j += 1
                u = h * j
                si_n = sine_integral(x * (u + 0.5 * h))
                f = self._phi(complex(u))
                s += _M_2_PI * f.real * (si_n - si)
                si = si_n
                if not _M_2_PI * abs(f) / j > eps:
                    return s

        upper = min(100.0, max(0.1, self.cornish_fisher_eps(eps))) / 2.0
        while abs(self._phi(complex(upper)) / upper) > eps:
            upper *= 2.0
        if not x < upper:
            return 1.0
        if scheme == Discretization.BroadieKayaExactSchemeLaguerre:
            value = _gauss_laguerre()(lambda u: self._ch(x, u))
        else:
            value = GaussLobattoIntegral(_NO_LIMIT, eps)(lambda u: self._ch(x, u), QL_EPSILON, upper)
        return max(0.0, min(1.0, value))


class _QuadraticExponentialStep(NamedTuple):
    """What a step of the quadratic exponential schemes needs and all paths share; ``s2`` is the part without V."""

    martingale: bool
    sigma: float
    kappa: float
    theta: float
    ex: float
    s2: float
    k0: float
    k1: float
    k2: float
    k3: float
    k4: float
    a_coef: float
    drift: float


_NORMAL_DISTRIBUTION: Final[CumulativeNormalDistribution] = CumulativeNormalDistribution()


def _evolve_quadratic_exponential(
    step: _QuadraticExponentialStep, s0: float, v0: float, dw0: float, dw1: float
) -> tuple[float, float]:
    """See L. Andersen, Efficient Simulation of the Heston Stochastic Volatility Model."""
    martingale, sigma, kappa, theta, ex, s2, k0, k1, k2, k3, k4, a_coef, drift = step
    m = theta + (v0 - theta) * ex
    # QuantLib v1.44.1 hestonprocess.cpp:409-412,444. At zero kappa the cached
    # variance term is already NaN, which fails the martingale check.
    if kappa != 0.0:
        s2 = v0 * sigma * sigma * ex / kappa * (1.0 - ex) + s2
    psi = s2 / (m * m)

    if psi < 1.5:
        two_over_psi = ieee.divide(2.0, psi)
        offset = two_over_psi - 1.0
        b2 = offset + ieee.sqrt(two_over_psi * offset)
        b = ieee.sqrt(b2)
        a = m / (1.0 + b2)
        if martingale:
            if not a_coef < ieee.divide(1.0, 2.0 * a):
                qassert.fail("illegal value")
            denominator = 1.0 - 2.0 * a_coef * a
            k0 = -a_coef * b2 * a / denominator + 0.5 * ieee.log(denominator) - (k1 + 0.5 * k3) * v0
        v1 = a * (b + dw1) * (b + dw1)
    else:
        p = (psi - 1.0) / (psi + 1.0)
        beta = (1.0 - p) / m
        u = _NORMAL_DISTRIBUTION(dw1)
        if martingale:
            if not a_coef < beta:
                qassert.fail("illegal value")
            k0 = -ieee.log(p + beta * (1.0 - p) / (beta - a_coef)) - (k1 + 0.5 * k3) * v0
        v1 = 0.0 if u <= p else ieee.log(ieee.divide(1.0 - p, 1.0 - u)) / beta

    return s0 * ieee.exp(drift + k0 + k1 * v0 + k2 * v1 + ieee.sqrt(k3 * v0 + k4 * v1) * dw0), v1


class HestonProcess(StochasticProcess):
    """Square-root stochastic-volatility process.

    # C++ parity: ``class HestonProcess : public StochasticProcess``.
    """

    __slots__ = (
        "_disc_scheme",
        "_dividend_yield",
        "_kappa",
        "_rho",
        "_risk_free_rate",
        "_s0",
        "_sigma",
        "_theta",
        "_v0",
    )

    def __init__(
        self,
        *,
        risk_free_rate: YieldTermStructure,
        dividend_yield: YieldTermStructure | None,
        s0: Quote,
        v0: float,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        discretization: Discretization = Discretization.QuadraticExponentialMartingale,
    ) -> None:
        super().__init__(EulerDiscretization())
        # NOTE the name: ``StochasticProcess`` already owns ``_discretization``
        # (the Euler/other *object* used by ``expectation`` / ``std_deviation``).
        # Storing the scheme enum under that name would silently replace it.
        self._disc_scheme: Discretization = discretization
        self._risk_free_rate: YieldTermStructure = risk_free_rate
        self._dividend_yield: YieldTermStructure | None = dividend_yield
        self._s0: Quote = s0
        self._v0: float = v0
        self._kappa: float = kappa
        self._theta: float = theta
        self._sigma: float = sigma
        self._rho: float = rho
        self._forward_rate_spreads: dict[tuple[float, float], float] = {}
        self._quadratic_exponential_steps: dict[tuple[float, float], _QuadraticExponentialStep] = {}
        self._path_grid: TimeGrid | None = None
        self._path_steps: list[_QuadraticExponentialStep] = []
        # C++ parity: hestonprocess.cpp:52-54 — register with all
        # observables so process notifies its own observers on change.
        risk_free_rate.register_with(self)
        if dividend_yield is not None:
            dividend_yield.register_with(self)
        s0.register_with(self)

    # --- inspectors -----------------------------------------------------

    @property
    def v0(self) -> float:
        """Initial variance.

        # C++ parity: ``HestonProcess::v0`` in hestonprocess.hpp:77.
        """
        return self._v0

    @property
    def kappa(self) -> float:
        """Mean-reversion speed of variance.

        # C++ parity: ``HestonProcess::kappa`` in hestonprocess.hpp:79.
        """
        return self._kappa

    @property
    def theta(self) -> float:
        """Long-term variance level.

        # C++ parity: ``HestonProcess::theta`` in hestonprocess.hpp:80.
        """
        return self._theta

    @property
    def sigma(self) -> float:
        """Volatility of variance.

        # C++ parity: ``HestonProcess::sigma`` in hestonprocess.hpp:81.
        """
        return self._sigma

    @property
    def rho(self) -> float:
        """Correlation between spot and variance Brownians.

        # C++ parity: ``HestonProcess::rho`` in hestonprocess.hpp:78.
        """
        return self._rho

    def s0(self) -> Quote:
        """Spot quote.

        # C++ parity: ``HestonProcess::s0`` in hestonprocess.hpp:83.
        """
        return self._s0

    def risk_free_rate(self) -> YieldTermStructure:
        """Risk-free yield curve.

        # C++ parity: ``HestonProcess::riskFreeRate`` in hestonprocess.hpp:85.
        """
        return self._risk_free_rate

    def dividend_yield(self) -> YieldTermStructure:
        """Dividend-yield curve; a process without one refuses.

        # C++ parity: ``HestonProcess::dividendYield`` in hestonprocess.hpp:84.
        """
        curve = self._dividend_yield
        qassert.require(curve is not None, "empty Handle cannot be dereferenced")
        assert curve is not None
        return curve

    def has_dividend_yield(self) -> bool:
        """Whether the process has a dividend curve: ``!dividendYield().empty()`` in C++."""
        return self._dividend_yield is not None

    # --- StochasticProcess overrides ------------------------------------

    def size(self) -> int:
        """State dimension = 2 (spot + variance).

        # C++ parity: ``HestonProcess::size`` in hestonprocess.cpp:57-59.
        """
        return 2

    def factors(self) -> int:
        """Independent Brownian factors. The exact schemes need a third one.

        # C++ parity: ``HestonProcess::factors`` in hestonprocess.cpp:61-65.
        """
        return 3 if self._disc_scheme in _EXACT_SCHEMES else 2

    def initial_values(self) -> npt.NDArray[np.float64]:
        """Initial state = (S(0), V(0)).

        # C++ parity: ``HestonProcess::initialValues`` in hestonprocess.cpp:67-69.
        """
        return np.array([self._s0.value(), self._v0], dtype=np.float64)

    def drift(self, t: float, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Drift of ``(ln S, V)``.

        # C++ parity: ``HestonProcess::drift`` in hestonprocess.cpp:71-82. A negative variance counts
        # as zero, but Reflection uses its absolute value and PartialTruncation uses it as it is.
        """
        v = float(x[1])
        if v > 0.0:
            vol = ieee.sqrt(v)
        else:
            vol = -ieee.sqrt(-v) if self._disc_scheme == Discretization.Reflection else 0.0
        r = self._risk_free_rate.forward_rate(
            t, t, Compounding.Continuous, Frequency.Annual
        ).rate()
        q = self.dividend_yield().forward_rate(
            t, t, Compounding.Continuous, Frequency.Annual
        ).rate()
        variance = v if self._disc_scheme == Discretization.PartialTruncation else vol * vol
        return np.array(
            [r - q - 0.5 * vol * vol, self._kappa * (self._theta - variance)], dtype=np.float64
        )

    def diffusion(self, t: float, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Diffusion matrix of ``(ln S, V)``.

        # C++ parity: ``HestonProcess::diffusion`` in hestonprocess.cpp:84-103. Where the variance is not
        # positive the volatility is almost zero, so that the matrix still shows the correlation.
        """
        del t  # the diffusion does not depend on time
        v = float(x[1])
        if v > 0.0:
            vol = ieee.sqrt(v)
        else:
            vol = -ieee.sqrt(-v) if self._disc_scheme == Discretization.Reflection else 1e-8
        sigma_vol = self._sigma * vol
        return np.array(
            [
                [vol, 0.0],
                [self._rho * sigma_vol, ieee.sqrt(1.0 - self._rho * self._rho) * sigma_vol],
            ],
            dtype=np.float64,
        )

    def apply(
        self,
        x0: npt.NDArray[np.float64],
        dx: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply an increment: ``S = S0 * exp(dx_S)``, ``V = V0 + dx_V``.

        # C++ parity: ``HestonProcess::apply`` in hestonprocess.cpp:105-111.
        """
        return np.array(
            [
                float(x0[0]) * ieee.exp(float(dx[0])),
                float(x0[1]) + float(dx[1]),
            ],
            dtype=np.float64,
        )

    def discretization(self) -> Discretization:
        """The path-discretization scheme in force.

        # C++ parity: the ``discretization_`` member (hestonprocess.hpp:99).
        """
        return self._disc_scheme

    def evolve(
        self,
        t0: float,
        x0: npt.NDArray[np.float64],
        dt: float,
        dw: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """One step of ``(S, V)`` with the scheme of this process.

        # C++ parity: ``HestonProcess::evolve`` (hestonprocess.cpp:336-490).
        """
        s0 = float(x0[0])
        v0 = float(x0[1])
        draws = [float(z) for z in dw]
        scheme = self._disc_scheme
        if scheme in _QUADRATIC_EXPONENTIAL:
            step = _evolve_quadratic_exponential(
                self._quadratic_exponential_step(t0, dt), s0, v0, draws[0], draws[1]
            )
        elif scheme in _EXACT_SCHEMES:
            step = self._evolve_exact(t0, s0, v0, dt, draws)
        elif scheme == Discretization.NonCentralChiSquareVariance:
            step = self._evolve_exact_variance(t0, s0, v0, dt, draws)
        else:
            step = self._evolve_truncated(t0, s0, v0, dt, draws)
        return np.array(step, dtype=np.float64)

    def _evolve_truncated(
        self, t0: float, s0: float, v0: float, dt: float, dw: list[float]
    ) -> tuple[float, float]:
        """PartialTruncation, FullTruncation and Reflection.

        See R. Lord, R. Koekkoek and D. van Dijk (2006), A Comparison of biased simulation schemes for
        stochastic volatility models.
        """
        scheme = self._disc_scheme
        sdt = ieee.sqrt(dt)
        sqrhov = ieee.sqrt(1.0 - self._rho * self._rho)
        if scheme == Discretization.Reflection:
            vol = ieee.sqrt(abs(v0))
        else:
            vol = ieee.sqrt(v0) if v0 > 0.0 else 0.0
        vol2 = self._sigma * vol
        mu = self._forward_rate_spread(t0, dt) - 0.5 * vol * vol
        variance = v0 if scheme == Discretization.PartialTruncation else vol * vol
        nu = self._kappa * (self._theta - variance)
        start = vol * vol if scheme == Discretization.Reflection else v0
        return (
            s0 * ieee.exp(mu * dt + vol * dw[0] * sdt),
            start + nu * dt + vol2 * sdt * (self._rho * dw[0] + sqrhov * dw[1]),
        )

    def _evolve_exact_variance(
        self, t0: float, s0: float, v0: float, dt: float, dw: list[float]
    ) -> tuple[float, float]:
        """NonCentralChiSquareVariance: the variance is drawn from its distribution.

        The equity is decorrelated from it with Ito's lemma for ``ln(S) - rho/sigma V``.
        """
        rho = self._rho
        sigma = self._sigma
        sqrhov = ieee.sqrt(1.0 - rho * rho)
        vol = ieee.sqrt(v0) if v0 > 0.0 else 0.0
        mu = self._forward_rate_spread(t0, dt) - 0.5 * vol * vol
        v1 = self._variance_distribution(v0, dw[1], dt)
        dy = (
            mu - rho / sigma * self._kappa * (self._theta - vol * vol)
        ) * dt + vol * sqrhov * dw[0] * ieee.sqrt(dt)
        return s0 * ieee.exp(dy + rho / sigma * (v1 - v0)), v1

    def evolve_path(self, time_grid: TimeGrid, dw: npt.NDArray[np.float64]) -> npt.NDArray[np.float64] | None:
        if self._disc_scheme not in _QUADRATIC_EXPONENTIAL or type(self).evolve is not HestonProcess.evolve:
            return None
        if self._path_grid is not time_grid:
            self._path_steps = [
                self._quadratic_exponential_step(time_grid[i], time_grid.dt(i)) for i in range(len(time_grid) - 1)
            ]
            self._path_grid = time_grid
        s, v = map(float, self.initial_values())
        spots, variances = [s], [v]
        draws = iter(dw.tolist())
        for step, dw0, dw1 in zip(self._path_steps, draws, draws, strict=True):
            s, v = _evolve_quadratic_exponential(step, s, v, dw0, dw1)
            spots.append(s)
            variances.append(v)
        return np.array([spots, variances])

    def _quadratic_exponential_step(self, t0: float, dt: float) -> _QuadraticExponentialStep:
        step = self._quadratic_exponential_steps.get((t0, dt))
        if step is not None:
            return step
        sigma, kappa, theta, rho = self._sigma, self._kappa, self._theta, self._rho
        ex = ieee.exp(-kappa * dt)
        g1 = 0.5
        g2 = 0.5
        # QuantLib v1.44.1 hestonprocess.cpp:416-421,430. The sign of A matters even at zero sigma.
        rho_over_sigma = ieee.divide(rho, sigma)
        kappa_rho_over_sigma = ieee.divide(kappa * rho, sigma)
        k1 = g1 * dt * (kappa_rho_over_sigma - 0.5) - rho_over_sigma
        k2 = g2 * dt * (kappa_rho_over_sigma - 0.5) + rho_over_sigma
        k3 = g1 * dt * (1 - rho * rho)
        k4 = g2 * dt * (1 - rho * rho)
        step = _QuadraticExponentialStep(
            martingale=self._disc_scheme == Discretization.QuadraticExponentialMartingale,
            sigma=sigma,
            kappa=kappa,
            theta=theta,
            ex=ex,
            s2=ieee.divide(theta * sigma * sigma, 2.0 * kappa) * (1.0 - ex) * (1.0 - ex),
            k0=ieee.divide(-rho * kappa * theta * dt, sigma),
            k1=k1,
            k2=k2,
            k3=k3,
            k4=k4,
            a_coef=k2 + 0.5 * k4,
            drift=self._forward_rate_spread(t0, dt) * dt,
        )
        self._quadratic_exponential_steps[t0, dt] = step
        return step

    def _evolve_exact(
        self, t0: float, s0: float, v0: float, dt: float, dw: list[float]
    ) -> tuple[float, float]:
        """The three schemes of Broadie and Kaya, which differ in the integration only."""
        kappa = self._kappa
        theta = self._theta
        rho = self._rho
        v1 = self._variance_distribution(v0, dw[1], dt)
        x = min(1.0 - QL_EPSILON, max(0.0, CumulativeNormalDistribution()(dw[2])))

        integral = _IntegratedVariance(self, v0, v1, dt)
        vds = Brent().solve(
            lambda xi: integral.cdf(xi, self._disc_scheme) - x, 1e-5, theta * dt, 0.1 * theta * dt
        )
        vdw = (v1 - v0 - kappa * theta * dt + kappa * vds) / self._sigma

        mu = self._forward_rate_spread(t0, dt) * dt - 0.5 * vds + rho * vdw
        sig = sqrt((1 - rho * rho) * vds)
        return s0 * ieee.exp(mu + sig * dw[0]), v1

    def _variance_distribution(self, v: float, dw: float, dt: float) -> float:
        """The variance after ``dt`` for a normal draw ``dw``.

        # C++ parity: ``HestonProcess::varianceDistribution``.
        """
        sigma2 = self._sigma * self._sigma
        kappa = self._kappa
        growth = 1 - ieee.exp(-kappa * dt)
        df = 4 * self._theta * kappa / sigma2
        ncp = 4 * kappa * ieee.exp(-kappa * dt) / (sigma2 * growth) * v
        p = min(1.0 - QL_EPSILON, max(0.0, CumulativeNormalDistribution()(dw)))
        return (
            sigma2
            * growth
            / (4 * kappa)
            * InverseNonCentralCumulativeChiSquareDistribution(df, ncp, 100)(p)
        )

    def _forward_rate_spread(self, t0: float, dt: float) -> float:
        """``r(t0, t0+dt) - q(t0, t0+dt)``, continuously compounded.

        # C++ parity: the ``riskFreeRate_->forwardRate(t0, t0+dt, Continuous)
        # - dividendYield_->forwardRate(t0, t0+dt, Continuous)`` pair that
        # every branch of ``HestonProcess::evolve`` computes.

        Every path asks for the same steps, so they are kept until a curve changes.
        """
        spread = self._forward_rate_spreads.get((t0, dt))
        if spread is None:
            r = self._risk_free_rate.forward_rate(t0, t0 + dt, Compounding.Continuous, Frequency.Annual).rate()
            q = self.dividend_yield().forward_rate(t0, t0 + dt, Compounding.Continuous, Frequency.Annual).rate()
            spread = r - q
            self._forward_rate_spreads[t0, dt] = spread
        return spread

    def update(self) -> None:
        self._forward_rate_spreads.clear()
        self._quadratic_exponential_steps.clear()
        self._path_grid = None
        super().update()

    def time(self, date: Date) -> float:
        """Year fraction via the risk-free curve's day counter.

        # C++ parity: ``HestonProcess::time`` — uses the risk-free curve's
        # day counter for date → time conversion.
        """
        return self._risk_free_rate.day_counter().year_fraction(
            self._risk_free_rate.reference_date(), date
        )

    def pdf(self, x: float, v: float, t: float, eps: float = 1e-3) -> float:
        """Joint density of ``(ln S, V)`` at time ``t``.

        # C++ parity: ``HestonProcess::pdf``. C++ first widens the bound of the integral until the
        # integrand is small, and then takes another bound. The loop is kept because ``eps`` only acts there.
        """
        sigma = self._sigma
        kappa = self._kappa
        rho = self._rho
        theta = self._theta
        v0 = self._v0

        k = sigma * sigma * (1 - ieee.exp(-kappa * t)) / (4 * kappa)
        a = ieee.log(
            self.dividend_yield().discount(t) / self._risk_free_rate.discount(t)
        ) + rho / sigma * (v - v0 - kappa * theta * t)

        x0 = ieee.log(self._s0.value())
        slope = 0.5 - rho * kappa / sigma
        upper = max(0.1, -(x - x0 - a) / slope)
        f = 0.0
        df = 1.0
        while df > 0.0 or f > 0.1 * eps:
            f1 = x - x0 - a + upper * slope
            f2 = -0.5 * f1 * f1 / (upper * (1 - rho * rho))
            df = (
                1
                / ieee.sqrt(2 * math.pi * (1 - rho * rho))
                * (
                    -0.5 / (upper * ieee.sqrt(upper)) * ieee.exp(f2)
                    + 1
                    / ieee.sqrt(upper)
                    * ieee.exp(f2)
                    * (-0.5 / (1 - rho * rho))
                    * (-1 / (upper * upper) * f1 * f1 + 2 / upper * f1 * slope)
                )
            )
            f = ieee.exp(f2) / ieee.sqrt(2 * math.pi * (1 - rho * rho) * upper)
            upper *= 1.5

        integral = _IntegratedVariance(self, v0, v, t)
        upper = 2.0 * integral.cornish_fisher_eps(1e-3)

        def conditional_density(y: float) -> float:
            """Density of ``ln(S)`` for the integrated variance ``y``, times the density of ``y``."""
            distance = x - x0 - a + y * slope
            return (
                integral.density(y)
                / sqrt(2 * math.pi * (1 - rho * rho) * y)
                * exp(-0.5 * (distance * distance) / (y * (1 - rho * rho)))
            )

        degrees = 4 * theta * kappa / (sigma * sigma)
        ncp = 4 * kappa * ieee.exp(-kappa * t) / ((sigma * sigma) * (1 - ieee.exp(-kappa * t))) * v0
        return (
            SegmentIntegral(100)(conditional_density, QL_EPSILON, upper)
            * BoostNonCentralChiSquared(degrees, ncp).pdf(v / k)
            / k
        )


__all__ = ["Discretization", "HestonProcess"]
