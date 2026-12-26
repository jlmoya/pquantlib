"""AnalyticRoughHestonEngine — European options in the rough Heston model by Fourier transform.

# C++ parity: ql/pricingengines/vanilla/analyticroughhestonengine.{hpp,cpp} (v1.44.1).

C++ calculates the characteristic function for one frequency after the other. Here many frequencies are calculated at once in
arrays: :meth:`AnalyticRoughHestonEngine._prepare` fills the cache that C++ has too, with the frequencies that an integration
is going to ask for. A complex array is a pair of real arrays, its last axis but one. The products of numpy's complex arrays
are fused multiply-adds on some processors, so their last bits would depend on the machine.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import numpy as np

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import Exercise
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.math import complex_functions, elementwise, ieee
from pquantlib.math.array import Array
from pquantlib.math.complex_functions import divide
from pquantlib.math.distributions.gamma_function import GammaFunction
from pquantlib.math.integrals.fourier_integration import FourierIntegration
from pquantlib.math.ode.fractional_adams import FractionalAdams, RiemannLiouvilleWeights
from pquantlib.math.ode.fractional_kernel_approximation import FractionalKernelApproximation
from pquantlib.models.equity.rough_heston_model import RoughHestonModel
from pquantlib.option import OptionArguments
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator
from pquantlib.pricingengines.generic_model_engine import GenericModelEngine
from pquantlib.time.date import Date

#: -1 for the product of two imaginary parts, 1 for that of an imaginary and a real part
_SIGNS: Final[Array] = np.array([[-1.0], [1.0]])


class Approximation(IntEnum):
    """How the fractional Riccati equation is solved.

    # C++ parity: ``AnalyticRoughHestonEngine::Approximation`` (analyticroughhestonengine.hpp:98).
    """

    AdamsPredictorCorrector = 0
    Pade = 1
    Lifted = 2


def _pairs(z: Sequence[complex]) -> Array:
    """The real parts and the imaginary parts."""
    return np.array([[v.real for v in z], [v.imag for v in z]])


def _numbers(pairs: Array) -> list[complex]:
    return [complex(re, im) for re, im in zip(*pairs.tolist(), strict=True)]


def _exp(z: complex) -> complex:
    """``std::exp``, also where the argument or the result is not finite. ``cmath.exp`` raises an exception there."""
    re, im = z.real, z.imag
    if re < 709.0 and cmath.isfinite(z):
        return cmath.exp(z)
    if im == 0.0:
        return complex(ieee.exp(re), im)
    if math.isinf(re) and not math.isfinite(im):
        return complex(re, math.nan) if re > 0.0 else 0j
    size = ieee.exp(re)
    return complex(size * ieee.cos(im), size * ieee.sin(im))


def _phi_function(p: int, theta: float) -> float:
    """``sum (-theta)^m / (m + p)!``, from which the weights of the exponential integrator are made.

    # C++ parity: ``phiFunction`` (analyticroughhestonengine.cpp:37-75).
    """
    if theta < 1.0:
        term = 1.0
        for k in range(2, p + 1):
            term /= k
        total = term
        for m in range(1, 24):
            term *= -theta / (m + p)
            total += term
            if abs(term) <= 1e-18 * abs(total):
                break
        return total

    e = ieee.expm1(-theta)
    if p == 1:
        return -e / theta
    if p == 2:
        return (theta + e) / (theta * theta)
    return (0.5 * theta * theta - theta - e) / (theta * theta * theta)


class _Riccati:
    """``c0 + (c1 + c2 h) h`` for many frequencies: the right hand side of the Riccati equation.

    # C++ parity: ``riccatiCoefficients`` (analyticroughhestonengine.cpp:266-283).
    """

    __slots__ = ("c0", "c1", "c2")

    def __init__(self, model: RoughHestonModel, z: Sequence[complex]) -> None:
        sigma = model.sigma()
        slope = 1j * (model.rho() * sigma)
        self.c0: list[complex] = [-0.5 * v * (v + 1j) for v in z]
        self.c1: list[complex] = [slope * v - model.kappa() for v in z]
        self.c2: float = 0.5 * sigma * sigma


class _RiccatiArray:
    """The same function for pairs of arrays."""

    __slots__ = ("_c0", "_c1", "_c2")

    def __init__(self, coefficients: _Riccati) -> None:
        self._c0: Array = _pairs(coefficients.c0)
        self._c1: Array = _pairs(coefficients.c1)
        self._c2: float = coefficients.c2

    def __call__(self, h: Array) -> Array:
        factor = self._c1 + self._c2 * h
        return self._c0 + (factor * h[0] + _SIGNS * (factor[::-1] * h[1]))


@dataclass(frozen=True, slots=True)
class _PadeCoefficients:
    """``y (p1 + y (p2 + y p3)) / (1 + y (q1 + y (q2 + y q3)))``, one frequency."""

    p1: complex = 0j
    p2: complex = 0j
    p3: complex = 0j
    q1: complex = 0j
    q2: complex = 0j
    q3: complex = 0j


def _det3(
    a11: complex,
    a12: complex,
    a13: complex,
    a21: complex,
    a22: complex,
    a23: complex,
    a31: complex,
    a32: complex,
    a33: complex,
) -> complex:
    return (
        a11 * (a22 * a33 - a23 * a32)
        - a12 * (a21 * a33 - a23 * a31)
        + a13 * (a21 * a32 - a22 * a31)
    )


def _pade_values(coefficients: Sequence[_PadeCoefficients], y: Array) -> Array:
    """The rational functions of all frequencies at every ``y``, which is the first axis of the result.

    # C++ parity: ``evaluatePade`` (analyticroughhestonengine.cpp:488-494).
    """
    y = y[:, np.newaxis, np.newaxis]
    p1, p2, p3 = (_pairs([getattr(c, name) for c in coefficients]) for name in ("p1", "p2", "p3"))
    q1, q2, q3 = (_pairs([getattr(c, name) for c in coefficients]) for name in ("q1", "q2", "q3"))
    numerator = y * (p1 + y * (p2 + y * p3))
    denominator = y * (q1 + y * (q2 + y * q3))
    denominator[:, 0] += 1.0
    return np.stack(
        complex_functions.divide_arrays(numerator[:, 0], numerator[:, 1], denominator[:, 0], denominator[:, 1]),
        axis=1,
    )


@dataclass(frozen=True, slots=True)
class _LiftedGrid:
    """What the lifted route needs for a maturity. It does not depend on the frequency.

    # C++ parity: ``AnalyticRoughHestonEngine::LiftedGrid`` (analyticroughhestonengine.hpp:182-199).
    """

    c: Array
    exp_dt: Array
    c_exp_dt: Array
    w0: Array
    w1: Array
    c_a: Array
    c_a_sum: float
    c_p: float
    c_q: float


class _APHelper:
    """The integrand of Andersen and Piterbarg with the price of Black and Scholes as control variate.

    # C++ parity: ``AnalyticRoughHestonEngine::AP_Helper`` (analyticroughhestonengine.cpp:80-142).
    """

    __slots__ = ("_alpha", "_engine", "_freq", "_fwd", "_s_alpha", "_strike", "_term", "_v_avg")

    def __init__(
        self, term: float, fwd: float, strike: float, alpha: float, engine: AnalyticRoughHestonEngine
    ) -> None:
        self._term: float = term
        self._fwd: float = fwd
        self._strike: float = strike
        self._alpha: float = alpha
        self._freq: float = ieee.log(fwd / strike)
        self._s_alpha: float = ieee.exp(alpha * self._freq)
        self._engine: AnalyticRoughHestonEngine = engine
        moment = engine.ch_f(complex(0.0, alpha), term).real
        qassert.require(
            moment > 0.0,
            "invalid characteristic function value; try to increase the number of fractional Riccati time steps",
        )
        self._v_avg: float = -8.0 * ieee.log(moment) / term

    def prepare(self, us: Sequence[float]) -> None:
        """Calculate the characteristic function for all of these points at once."""
        self._engine._prepare(  # pyright: ignore[reportPrivateUsage]
            [complex(u, -self._alpha - 1.0) for u in us], self._term
        )

    def __call__(self, u: float) -> float:
        z = complex(u, -self._alpha)
        z_prime = complex(u, -self._alpha - 1.0)
        phi_bs = _exp(
            -0.5 * self._v_avg * self._term * (z_prime * z_prime + complex(-z_prime.imag, z_prime.real))
        )
        phi = self._engine.ch_f(z_prime, self._term)
        # The Adams scheme grows without bound where its steps are too long for the frequency. The true value is not
        # above 1 and falls exponentially.
        if not cmath.isfinite(phi) or phi.real * phi.real + phi.imag * phi.imag > 1.0:
            phi = 0j
        amplitude = _exp(complex(0.0, u * self._freq)) * (phi_bs - phi)
        return complex_functions.divide(amplitude, z * z_prime).real * self._s_alpha

    def control_variate_value(self) -> float:
        return BlackCalculator.from_type_strike(
            OptionType.Call, self._strike, self._fwd, ieee.sqrt(self._v_avg * self._term)
        ).value()

    def v_avg(self) -> float:
        return self._v_avg


class AnalyticRoughHestonEngine(GenericModelEngine[RoughHestonModel, OptionArguments, OneAssetOptionResults]):
    """Engine for European options in the rough Heston model.

    # C++ parity: ``class AnalyticRoughHestonEngine`` (analyticroughhestonengine.hpp:90-233).

    The characteristic function is that of the Heston model with a fractional Riccati equation, for which there are three routes:

    * ``AdamsPredictorCorrector``, the reference. The effort grows with the square of ``time_steps``.
    * ``Pade``, a rational function with the right behaviour for short and for long times. It is precise for strongly
      negative correlations and loses a few percent towards zero and positive ones.
    * ``Lifted``, a sum of ``n_factors`` exponentials instead of the kernel, which makes the equation a system of usual ones.

    The other routes do not use ``n_factors``. See O. El Euch and M. Rosenbaum, The characteristic function of rough Heston
    models, Mathematical Finance 29(1), 3-38 (2019), J. Gatheral and R. Radoicic, Rational approximation of the rough Heston
    solution, International Journal of Theoretical and Applied Finance 22(3), 1950010 (2019), and E. Abi Jaber, Lifting the
    Heston model, Quantitative Finance 19(12), 1995-2013 (2019).
    """

    Integration = FourierIntegration
    Approximation = Approximation
    AdamsPredictorCorrector = Approximation.AdamsPredictorCorrector
    Pade = Approximation.Pade
    Lifted = Approximation.Lifted

    def __init__(
        self,
        model: RoughHestonModel,
        integration_order: int = 128,
        time_steps: int = 256,
        approximation: Approximation = Approximation.AdamsPredictorCorrector,
        n_factors: int = 20,
    ) -> None:
        """Engine with Gauss-Laguerre integration."""
        integration = FourierIntegration.gauss_laguerre(integration_order)
        qassert.require(time_steps > 0, "at least one time step required")
        qassert.require(n_factors > 0, "at least one lifted factor required")
        super().__init__(OptionArguments(), OneAssetOptionResults(), model)
        self._rough_heston: RoughHestonModel = model
        self._integration: FourierIntegration = integration
        self._time_steps: int = time_steps
        self._andersen_piterbarg_epsilon: float = 1e-25
        self._alpha: float = -0.5
        self._approximation: Approximation = approximation
        self._n_factors: int = n_factors
        self._evaluations: int = 0
        self._ch_f_cache: dict[tuple[float, float, float], complex] = {}
        self._lifted_grids: dict[float, _LiftedGrid] = {}
        self._unit_weights: RiemannLiouvilleWeights | None = None
        self._fractional_weights: RiemannLiouvilleWeights | None = None

    @classmethod
    def with_integration(
        cls,
        model: RoughHestonModel,
        integration: FourierIntegration,
        time_steps: int = 256,
        andersen_piterbarg_epsilon: float = 1e-25,
        alpha: float = -0.5,
        approximation: Approximation = Approximation.AdamsPredictorCorrector,
        n_factors: int = 20,
    ) -> AnalyticRoughHestonEngine:
        """Engine with any integration. ``alpha`` dampens the payoff; the moments are finite for ``-1 < alpha < 0``."""
        qassert.require(time_steps > 0, "at least one time step required")
        qassert.require(-1.0 < alpha < 0.0, f"alpha ({alpha:g}) must be in (-1, 0)")
        engine = cls(model, 1, time_steps, approximation, n_factors)
        engine._integration = integration
        engine._andersen_piterbarg_epsilon = andersen_piterbarg_epsilon
        engine._alpha = alpha
        return engine

    def update(self) -> None:
        self._ch_f_cache.clear()
        # They depend on the Hurst exponent.
        self._lifted_grids.clear()
        self._unit_weights = None
        self._fractional_weights = None
        super().update()

    def number_of_evaluations(self) -> int:
        """How often the last price asked for the integrand."""
        return self._evaluations

    # --- characteristic function ---------------------------------------------------------------------------------------

    def ch_f(self, z: complex, t: float) -> complex:
        """``E[exp(i z ln(S_t / F_t))]``, the characteristic function of the logarithm of the asset over its forward."""
        key = (z.real, z.imag, t)
        value = self._ch_f_cache.get(key)
        if value is None:
            value = _exp(self.ln_ch_f(z, t))
            self._ch_f_cache[key] = value
        return value

    def ln_ch_f(self, z: complex, t: float) -> complex:
        """The logarithm of :meth:`ch_f`."""
        return self._ln_ch_f([z], t)[0]

    def riccati_solution(self, z: complex, t: float) -> complex:
        """The solution ``h(z, t)`` of the fractional Riccati equation, by the route of the engine."""
        qassert.require(t > 0.0, "maturity must be positive")
        with np.errstate(all="ignore"):
            if self._approximation == Approximation.AdamsPredictorCorrector:
                return _numbers(self._adams([z], t)[-1])[0]
            if self._approximation == Approximation.Pade:
                model = self._rough_heston
                y = model.sigma() * ieee.power(t, model.hurst() + 0.5)
                return _numbers(_pade_values(self._pade_coefficients([z]), np.array([y]))[0])[0]
            return _numbers(self._lifted([z], t)[0])[0]

    def _prepare(self, z: Sequence[complex], t: float) -> None:
        """Put the characteristic function of these frequencies into the cache."""
        cache = self._ch_f_cache
        missing = {(v.real, v.imag, t): v for v in z if (v.real, v.imag, t) not in cache}
        if not missing:
            return
        try:
            values = self._ln_ch_f(list(missing.values()), t)
        except LibraryException:
            # The integration will come to the frequency that fails.
            return
        for key, value in zip(missing, values, strict=True):
            cache[key] = _exp(value)

    def _ln_ch_f(self, z: Sequence[complex], t: float) -> list[complex]:
        with np.errstate(all="ignore"):
            if self._approximation == Approximation.AdamsPredictorCorrector:
                return self._ln_ch_f_of_solution(self._adams(z, t), t)
            if self._approximation == Approximation.Pade:
                model = self._rough_heston
                times = np.arange(self._time_steps + 1, dtype=np.float64) * (t / self._time_steps)
                y = model.sigma() * elementwise.power(times, model.hurst() + 0.5)
                return self._ln_ch_f_of_solution(list(_pade_values(self._pade_coefficients(z), y)), t)
            _, f_integral, psi_integral = self._lifted(z, t)
            model = self._rough_heston
            return _numbers(model.v0() * f_integral + model.kappa() * model.theta() * psi_integral)

    def _ln_ch_f_of_solution(self, h: list[Array], t: float) -> list[complex]:
        """# C++ parity: the end of ``lnChFAdams`` and ``lnChFPade`` (analyticroughhestonengine.cpp:300-342)."""
        model = self._rough_heston
        order = 1.0 - (model.hurst() + 0.5)
        if self._unit_weights is None:
            self._unit_weights = RiemannLiouvilleWeights(1.0, self._time_steps)
        if self._fractional_weights is None or self._fractional_weights.alpha() != order:
            self._fractional_weights = RiemannLiouvilleWeights(order, self._time_steps)
        dt = t / self._time_steps
        return _numbers(
            model.kappa() * model.theta() * self._unit_weights.integrate(h, dt)
            + model.v0() * self._fractional_weights.integrate(h, dt)
        )

    # --- the three routes ----------------------------------------------------------------------------------------------

    def _adams(self, z: Sequence[complex], t: float) -> list[Array]:
        """The solutions at all times of the grid."""
        model = self._rough_heston
        right_hand_side = _RiccatiArray(_Riccati(model, z))

        def ode(_: float, h: Array) -> Array:
            return right_hand_side(h)

        return FractionalAdams(model.hurst() + 0.5).solve(ode, np.zeros((2, len(z))), t, self._time_steps)

    def _pade_coefficients(self, z: Sequence[complex]) -> list[_PadeCoefficients]:
        """The rational functions of J. Gatheral and R. Radoicic with numerator and denominator of degree 3.

        # C++ parity: ``padeCoefficients`` (analyticroughhestonengine.cpp:345-486).

        Their first three terms for short times and for long times are those of the solution.
        """
        model = self._rough_heston
        kappa = model.kappa()
        sigma = model.sigma()
        rho = model.rho()
        a = model.hurst() + 0.5
        gamma = GammaFunction.value
        g1, g2, g3 = gamma(1.0 + a), gamma(1.0 + 2.0 * a), gamma(1.0 + 3.0 * a)
        # 0 at the poles of the gamma function
        r1 = ieee.divide(1.0, g1)
        s1 = ieee.divide(1.0, gamma(1.0 - a))
        s2 = ieee.divide(1.0, gamma(1.0 - 2.0 * a))

        riccati = _Riccati(model, z)
        c2 = riccati.c2
        result: list[_PadeCoefficients] = []
        for v, c0, c1 in zip(z, riccati.c0, riccati.c1, strict=True):
            if abs(c0) < 1e-14:
                # The solution is 0, and the system below would be singular.
                result.append(_PadeCoefficients())
                continue

            b1 = c0 * r1
            b2 = c1 * b1 * (g1 / g2)
            b3 = (c1 * b2 + c2 * b1 * b1) * (g2 / g3)
            beta1 = b1 / sigma
            beta2 = b2 / (sigma * sigma)
            beta3 = b3 / (sigma * sigma * sigma)

            w = kappa / sigma - 1j * (rho * v)
            root = complex_functions.sqrt(v * (v + 1j) + w * w)
            name = f"({v.real:g},{v.imag:g})"
            qassert.require(
                abs(root) > 1e-8,
                f"Pade approximation is singular at z = {name}; use the Adams predictor-corrector engine for this contour point",
            )
            gamma0 = (w - root) / sigma
            gamma1 = divide(-gamma0 * s1, root)
            gamma2 = divide(gamma0 * s2, root * root) + divide(0.5 * sigma * gamma1 * gamma1, root)

            det = _det3(gamma0, gamma1, gamma2, -beta1, gamma0, gamma1, -beta2, -beta1, gamma0)
            qassert.require(
                abs(det) > 1e-12,
                f"Pade denominator system is ill-conditioned at z = {name}; "
                "use the Adams predictor-corrector engine for this contour point",
            )
            q1 = divide(_det3(beta1, gamma1, gamma2, beta2, gamma0, gamma1, beta3, -beta1, gamma0), det)
            q2 = divide(_det3(gamma0, beta1, gamma2, -beta1, beta2, gamma1, -beta2, beta3, gamma0), det)
            q3 = divide(_det3(gamma0, gamma1, beta1, -beta1, gamma0, beta2, -beta2, -beta1, beta3), det)
            result.append(
                _PadeCoefficients(beta1, beta2 + beta1 * q1, beta3 + beta2 * q1 + beta1 * q2, q1, q2, q3)
            )
        return result

    def _lifted_grid(self, t: float) -> _LiftedGrid:
        """# C++ parity: ``liftedGrid`` (analyticroughhestonengine.cpp:511-557)."""
        grid = self._lifted_grids.get(t)
        if grid is not None:
            return grid
        kernel = FractionalKernelApproximation(self._rough_heston.hurst() + 0.5, self._n_factors, t)
        dt = t / self._time_steps
        rows: list[tuple[float, ...]] = []
        c_a_sum = c_p = c_q = 0.0
        for c, x in zip(kernel.weights().tolist(), kernel.rates().tolist(), strict=True):
            theta = x * dt
            p1, p2, p3 = (_phi_function(p, theta) for p in (1, 2, 3))
            exp_dt = ieee.exp(-theta)
            c_a = c * dt * p1
            # The weights of F at the start and at the end of a step add up to dt p1.
            rows.append((c, exp_dt, c * exp_dt, dt * (p1 - p2), dt * p2, c_a))
            c_a_sum += c_a
            c_p += c * dt * dt * p2
            c_q += c * dt * dt * p3
        columns = np.array(rows).T[:, :, np.newaxis, np.newaxis]
        grid = _LiftedGrid(*columns, c_a_sum=c_a_sum, c_p=c_p, c_q=c_q)
        self._lifted_grids[t] = grid
        return grid

    def _lifted(self, z: Sequence[complex], t: float) -> tuple[Array, Array, Array]:
        """The solution at ``t`` of the system of usual equations, and its two integrals.

        # C++ parity: ``solveLiftedRiccati`` (analyticroughhestonengine.cpp:559-613).

        The mean reversion of each factor is integrated exactly, and the function of the sum of the factors as if it were
        linear over a step.
        """
        g = self._lifted_grid(t)
        rate = _RiccatiArray(_Riccati(self._rough_heston, z))
        dt = t / self._time_steps

        psi = np.zeros((g.c.shape[0], 2, len(z)))
        terms = np.empty((g.c.shape[0] + 1, 2, len(z)))
        psi_n = np.zeros((2, len(z)))
        f = rate(psi_n)
        f_integral = np.zeros_like(f)
        psi_integral = np.zeros_like(f)
        for _ in range(self._time_steps):
            # ``np.add.reduce`` adds the rows one after the other, as C++ does.
            terms[0] = g.c_a_sum * f
            np.multiply(g.c_exp_dt, psi, out=terms[1:])
            f_predicted = rate(np.add.reduce(terms, axis=0))
            step_integral = np.add.reduce(g.c_a * psi, axis=0)
            psi = g.exp_dt * psi + g.w0 * f + g.w1 * f_predicted
            psi_n = np.add.reduce(g.c * psi, axis=0)
            f_next = rate(psi_n)
            f_integral += 0.5 * dt * (f + f_next)
            psi_integral += step_integral + g.c_p * f + g.c_q * (f_next - f)
            f = f_next
        return psi_n, f_integral, psi_integral

    # --- pricing -------------------------------------------------------------------------------------------------------

    def price_vanilla_payoff(self, payoff: PlainVanillaPayoff, maturity: float) -> float:
        """The price of a European option with the exercise at the time ``maturity``."""
        qassert.require(maturity > 0.0, "maturity must be positive")
        process = self._rough_heston.process()
        fwd = (
            process.s0().value()
            * process.dividend_yield().discount(maturity)
            / process.risk_free_rate().discount(maturity)
        )
        return self._price(payoff, maturity, fwd)

    def price_vanilla_payoff_at_date(self, payoff: PlainVanillaPayoff, maturity: Date) -> float:
        """The price of a European option with the exercise at a date: C++'s overload of ``priceVanillaPayoff``."""
        process = self._rough_heston.process()
        fwd = (
            process.s0().value()
            * process.dividend_yield().discount(maturity)
            / process.risk_free_rate().discount(maturity)
        )
        return self._price(payoff, process.risk_free_rate().time_from_reference(maturity), fwd)

    def _price(self, payoff: PlainVanillaPayoff, maturity: float, fwd: float) -> float:
        """# C++ parity: the private ``priceVanillaPayoff`` (analyticroughhestonengine.cpp:688-752)."""
        qassert.require(maturity > 0.0, "maturity must be positive")
        model = self._rough_heston
        process = model.process()
        qassert.require(process.s0().value() > 0.0, "negative or null underlying given")

        dr = process.risk_free_rate().discount(maturity)
        strike = payoff.strike()
        rho = model.rho()
        v0 = model.v0()
        a = model.hurst() + 0.5
        self._evaluations = 0

        # The decay of the characteristic function, which is that of Heston for a = 1. The rest is a heuristic.
        c_inf = (
            ieee.sqrt(1.0 - rho * rho)
            / model.sigma()
            * (
                v0 * ieee.power(maturity, 1.0 - a) / GammaFunction.value(2.0 - a)
                + model.kappa() * model.theta() * maturity
            )
        )
        epsilon = self._andersen_piterbarg_epsilon * math.pi / (ieee.sqrt(strike * fwd) * dr)

        def u_max() -> float:
            return FourierIntegration.andersen_piterbarg_integration_limit(c_inf, epsilon, v0, maturity)

        helper = _APHelper(maturity, fwd, strike, self._alpha, self)
        cv_value = helper.control_variate_value()
        scaling = max(
            0.25, min(1000.0, ieee.divide(0.25, ieee.sqrt(0.5 * helper.v_avg() * maturity)))
        )

        integration = self._integration
        if not integration.is_adaptive_integration():
            # The points do not depend on the function, so an integration of 0 tells which they are.
            points: list[float] = []

            def record(u: float) -> float:
                points.append(u)
                return 0.0

            integration.calculate(c_inf, record, u_max, scaling)
            helper.prepare(points)

        h_cv = fwd / math.pi * integration.calculate(c_inf, helper, u_max, scaling)
        self._evaluations += integration.number_of_evaluations()

        if payoff.option_type() == OptionType.Call:
            return (cv_value + h_cv) * dr
        if payoff.option_type() == OptionType.Put:
            return (cv_value + h_cv - (fwd - strike)) * dr
        raise LibraryException("unknown option type")

    def calculate(self) -> None:
        exercise = self._arguments.exercise
        assert exercise is not None
        qassert.require(exercise.type() == Exercise.Type.European, "not an European option")
        payoff = self._arguments.payoff
        if not isinstance(payoff, PlainVanillaPayoff):
            raise LibraryException("non plain vanilla payoff given")
        self._results.reset()
        self._results.value = self.price_vanilla_payoff_at_date(payoff, exercise.last_date())


__all__ = ["AnalyticRoughHestonEngine", "Approximation"]
