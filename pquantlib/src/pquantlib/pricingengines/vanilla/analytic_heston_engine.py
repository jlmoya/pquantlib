"""AnalyticHestonEngine — Heston model analytic engine via Fourier transform.

# C++ parity: ql/pricingengines/vanilla/analytichestonengine.{hpp,cpp}
# — ``class AnalyticHestonEngine : public
# GenericModelEngine<HestonModel, VanillaOption::arguments,
# VanillaOption::results>``.

Prices a plain-vanilla European option under the Heston dynamics by inverting
the characteristic function. Two families of complex-log formula, exactly as in
C++:

* ``Gatheral`` / ``BranchCorrection`` — the classic two-integral form::

      Call = spot*dd*(p1 + 0.5) - strike*dr*(p2 + 0.5)
      Put  = spot*dd*(p1 - 0.5) - strike*dr*(p2 - 0.5)

  with ``p_j = (1/pi) * Integral_0^inf Fj(phi) dphi``.

* ``AndersenPiterbarg`` and relatives (``AndersenPiterbargOptCV``,
  ``AsymptoticChF``, ``AngledContour``, ``AngledContourNoCV``, ``OptimalCV``) —
  a single integral of the difference between the Heston chF and a control
  variate whose price is known in closed form::

      Call = (controlVariateValue + h_cv) * dr
      Put  = (controlVariateValue + h_cv - (fwd - strike)) * dr

Quadrature
----------
``Integration`` mirrors ``AnalyticHestonEngine::Integration``: a small tagged
union over QuantLib's Gaussian quadratures and adaptive integrators, with the
same ``integrand1`` / ``integrand2`` / ``integrand3`` substitutions. The
``integration_order`` is the number of nodes.

Constructors
------------
C++ has three; Python spells the two non-default ones as classmethods, matching
the repo's ``FlatForward.from_rate`` / ``TimeGrid.with_mandatory`` convention:

* ``AnalyticHestonEngine(model, integration_order=144)``
  -> Gauss-Laguerre of that order, ``OptimalCV``,
  ``andersenPiterbargEpsilon = Null<Real>()``. That last one is not an
  oversight and not a "must be supplied later" marker: Gauss-Laguerre never
  asks the Andersen-Piterbarg limit for an upper bound, so the epsilon is
  computed into a value nothing reads. This is the constructor almost every
  caller uses, including ``BatesEngine``'s siblings and the test suite.
* ``AnalyticHestonEngine.with_lobatto(model, rel_tolerance, max_evaluations)``
  -> adaptive Gauss-Lobatto, ``OptimalCV``, ``andersenPiterbargEpsilon = 1e-40``.
* ``AnalyticHestonEngine.with_integration(model, cpx_log, integration,
  andersen_piterbarg_epsilon=1e-25, alpha=-0.5)`` -> full control.

As in C++ no engine calls :class:`OptimalAlpha`. It finds a good ``alpha`` for the last constructor.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from enum import IntEnum
from typing import TYPE_CHECKING, NamedTuple

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import Exercise
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.math import ieee
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.expm1 import expm1, log1p
from pquantlib.math.ieee import divide, log, sqrt
from pquantlib.math.integrals.exponential_integrals import ci, si
from pquantlib.math.integrals.fourier_integration import FourierIntegration
from pquantlib.math.optimization.boost_minima import brent_find_minima
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.option import OptionArguments
from pquantlib.payoffs import OptionType, PlainVanillaPayoff, TypePayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator
from pquantlib.pricingengines.generic_engine import GenericEngine

if TYPE_CHECKING:
    from pquantlib.time.date import Date

#: C++ ``Null<Real>()`` == ``std::numeric_limits<float>::max()``
#: (ql/utilities/null.hpp). NOT ``QL_MAX_REAL``: ``Null<Real>`` deliberately
#: picks the *float* maximum so it round-trips through a ``float``. The
#: distinction matters here — the first ``AnalyticHestonEngine`` constructor
#: leaves ``andersenPiterbargEpsilon_`` at ``Null<Real>()``, and
#: ``FourierIntegration::calculate`` compares its ``maxBound()`` against the same
#: sentinel.
_NULL_REAL = 3.4028234663852886e38


class ComplexLogFormula(IntEnum):
    """Which complex-logarithm / control-variate formulation the engine uses.

    # C++ parity: ``enum ComplexLogFormula`` nested in
    # ``AnalyticHestonEngine`` (analytichestonengine.hpp:102-120, v1.44.1).
    # Exposed at module level and re-exported as ``AnalyticHestonEngine.Gatheral``
    # etc. so call sites read like the C++ ``AnalyticHestonEngine::Gatheral``.
    """

    #: Gatheral form of the characteristic function w/o control variate.
    Gatheral = 0
    #: Old branch-correction form of the characteristic function w/o control variate.
    BranchCorrection = 1
    #: Gatheral form with Andersen-Piterbarg control variate.
    AndersenPiterbarg = 2
    #: As AndersenPiterbarg, with a slightly better control variate.
    AndersenPiterbargOptCV = 3
    #: Gatheral form with an asymptotic expansion of the chF as control variate.
    AsymptoticChF = 4
    #: Angled contour shift integral with control variate.
    AngledContour = 5
    #: Angled contour shift integral w/o control variate.
    AngledContourNoCV = 6
    #: Auto-select the best control variate from the above.
    OptimalCV = 7


#: # C++ parity: ``typedef FourierIntegration Integration`` in ``AnalyticHestonEngine`` (analytichestonengine.hpp, v1.44.1).
Integration = FourierIntegration


class AP_Helper:  # noqa: N801  (C++ class name, character for character)
    """Integrand for the Andersen-Piterbarg / angled-contour control variates.

    # C++ parity: ``class AnalyticHestonEngine::AP_Helper``
    # (analytichestonengine.hpp:200-218, .cpp:448-576, v1.44.1). Also reachable as
    # ``AnalyticHestonEngine.AP_Helper``.

    ``ExponentialFittingHestonEngine`` uses this class directly with its own
    fixed 64-node quadrature, which is why it is public in C++ and public here.
    """

    __slots__ = (
        "_alpha",
        "_ch_f",
        "_cpx_log",
        "_engine",
        "_freq",
        "_fwd",
        "_has_add_on_term",
        "_phi",
        "_psi",
        "_s_alpha",
        "_strike",
        "_tan_phi",
        "_term",
        "_v_avg",
    )

    def __init__(
        self,
        term: float,
        fwd: float,
        strike: float,
        cpx_log: ComplexLogFormula,
        engine: AnalyticHestonEngine | None,
        alpha: float = -0.5,
    ) -> None:
        """# C++ parity: ``AP_Helper::AP_Helper`` (.cpp:448-505)."""
        qassert.require(engine is not None, "pricing engine required")
        assert engine is not None
        self._term: float = term
        self._fwd: float = fwd
        self._strike: float = strike
        self._freq: float = ieee.log(divide(fwd, strike))
        self._cpx_log: ComplexLogFormula = cpx_log
        self._engine: AnalyticHestonEngine = engine
        self._ch_f: Callable[[complex], complex] = engine.ch_f_at(term)
        self._has_add_on_term: bool = type(engine).add_on_term is not AnalyticHestonEngine.add_on_term
        self._alpha: float = alpha
        self._s_alpha: float = ieee.exp(alpha * self._freq)

        model = engine.model()
        v0 = model.v0()
        kappa = model.kappa()
        theta = model.theta()
        sigma = model.sigma()
        rho = model.rho()

        self._v_avg: float = 0.0
        self._tan_phi: float = 0.0
        self._phi: complex = 0j
        self._psi: complex = 0j

        if cpx_log == ComplexLogFormula.AndersenPiterbarg:
            self._v_avg = ieee.divide((1 - ieee.exp(-kappa * term)) * (v0 - theta), kappa * term) + theta
            return
        if cpx_log == ComplexLogFormula.AndersenPiterbargOptCV:
            self._v_avg = ieee.divide(-8.0 * ieee.log(engine.ch_f(complex(0, alpha), term).real), term)
            return
        if cpx_log not in (
            ComplexLogFormula.AsymptoticChF,
            ComplexLogFormula.AngledContour,
            ComplexLogFormula.AngledContourNoCV,
        ):
            raise LibraryException("unknown control variate")

        # C++ parity: .cpp:478-501 — AsymptoticChF falls through into
        # AngledContour, which falls through into AngledContourNoCV, so the
        # later assignments run for the earlier cases too.
        if cpx_log == ComplexLogFormula.AsymptoticChF:
            rho_bar = ieee.sqrt(1 - rho * rho)
            self._phi = -(v0 + term * kappa * theta) / sigma * complex(rho_bar, rho)
            self._psi = (
                complex(
                    (kappa - 0.5 * rho * sigma) * (v0 + term * kappa * theta)
                    + kappa * theta * ieee.log(4 * (1 - rho * rho)),
                    -(
                        (0.5 * rho * rho * sigma - kappa * rho)
                        / rho_bar
                        * (v0 + kappa * theta * term)
                        - 2 * kappa * theta * math.atan(rho / rho_bar)
                    ),
                )
                / (sigma * sigma)
            )
        if cpx_log in (ComplexLogFormula.AsymptoticChF, ComplexLogFormula.AngledContour):
            self._v_avg = ieee.divide((1 - ieee.exp(-kappa * term)) * (v0 - theta), kappa * term) + theta

        r = rho - ieee.divide(sigma * self._freq, v0 + kappa * theta * term)
        # C++ parity: .cpp:497-499 — boost::math::sign(freq) is -1/0/+1.
        sign_freq = (self._freq > 0.0) - (self._freq < 0.0)
        self._tan_phi = ieee.tan((math.pi / 12 * sign_freq) if r * self._freq < 0.0 else 0.0)

    def __call__(self, u: float) -> float:
        """# C++ parity: ``AP_Helper::operator()`` (.cpp:507-548)."""
        if self._has_add_on_term:
            engine = self._engine
            qassert.require(
                engine.add_on_term(u, self._term, 1) == 0
                and engine.add_on_term(u, self._term, 2) == 0,
                "only Heston model is supported",
            )
        i = 1j
        cpx_log = self._cpx_log
        # v1.44.1 analytichestonengine.cpp:447-461. At zero strike the phase is
        # infinite and std::exp(i * phase) has two NaN components.
        phase = u * self._freq
        oscillation = cmath.exp(complex(0.0, phase)) if math.isfinite(phase) else complex(math.nan, math.nan)

        if cpx_log in (
            ComplexLogFormula.AngledContour,
            ComplexLogFormula.AngledContourNoCV,
            ComplexLogFormula.AsymptoticChF,
        ):
            h_u = complex(u, u * self._tan_phi - self._alpha)
            h_prime = h_u - i

            phi_bs = 0j
            if cpx_log == ComplexLogFormula.AngledContour:
                phi_bs = cmath.exp(
                    -0.5
                    * self._v_avg
                    * self._term
                    * (h_prime * h_prime + complex(-h_prime.imag, h_prime.real))
                )
            elif cpx_log == ComplexLogFormula.AsymptoticChF:
                phi_bs = cmath.exp(u * complex(1, self._tan_phi) * self._phi + self._psi)

            return (
                ieee.exp(-u * self._tan_phi * self._freq)
                * (
                    oscillation
                    * complex(1, self._tan_phi)
                    * (phi_bs - self._ch_f(h_prime))
                    / (h_u * h_prime)
                ).real
                * self._s_alpha
            )

        if cpx_log in (
            ComplexLogFormula.AndersenPiterbarg,
            ComplexLogFormula.AndersenPiterbargOptCV,
        ):
            z = complex(u, -self._alpha)
            z_prime = complex(u, -self._alpha - 1)
            phi_bs = cmath.exp(
                -0.5
                * self._v_avg
                * self._term
                * (z_prime * z_prime + complex(-z_prime.imag, z_prime.real))
            )
            return (
                oscillation
                * (phi_bs - self._ch_f(z_prime))
                / (z * z_prime)
            ).real * self._s_alpha

        raise LibraryException("unknown control variate")

    def control_variate_value(self) -> float:
        """Closed-form price of the control variate.

        # C++ parity: ``AP_Helper::controlVariateValue`` (.cpp:550-576).
        """
        cpx_log = self._cpx_log
        if cpx_log in (
            ComplexLogFormula.AngledContour,
            ComplexLogFormula.AndersenPiterbarg,
            ComplexLogFormula.AndersenPiterbargOptCV,
        ):
            return BlackCalculator.from_type_strike(
                OptionType.Call,
                self._strike,
                self._fwd,
                ieee.sqrt(self._v_avg * self._term),
            ).value()

        if cpx_log == ComplexLogFormula.AsymptoticChF:
            qassert.require(self._alpha == -0.5, "alpha must be equal to -0.5")
            phi_freq = complex(self._phi.real, self._phi.imag + self._freq)
            return (
                self._fwd
                - ieee.sqrt(self._strike * self._fwd)
                / math.pi
                * (
                    cmath.exp(self._psi)
                    * (
                        -2.0 * ci(-0.5 * phi_freq) * cmath.sin(0.5 * phi_freq)
                        + cmath.cos(0.5 * phi_freq) * (math.pi + 2.0 * si(0.5 * phi_freq))
                    )
                ).real
            )

        if cpx_log == ComplexLogFormula.AngledContourNoCV:
            alpha = self._alpha
            return (
                (self._fwd if alpha <= 0.0 else 0.0)
                - (self._strike if alpha <= -1.0 else 0.0)
                - 0.5 * (self._fwd if alpha == 0.0 else 0.0)
                + 0.5 * (self._strike if alpha == -1.0 else 0.0)
            )

        raise LibraryException("unknown control variate")


class _Parameters(NamedTuple):
    kappa: float
    theta: float
    sigma: float
    v0: float
    rho: float


class _BranchCorrectedFj:
    """Integrand of the classic form with the older complex logarithm, for ``j = 1`` or ``j = 2``.

    # C++ parity: the ``BranchCorrection`` branch of ``AnalyticHestonEngine::Fj_Helper::operator()``.

    It follows the imaginary part of the logarithm from one call to the next, so each integral needs an
    object of its own and the order of the nodes matters.
    """

    __slots__ = ("_add_on_term", "_b", "_g_km1", "_j", "_log_moneyness", "_model", "_t0", "_term")

    def __init__(
        self,
        model: _Parameters,
        add_on_term: Callable[[float, float, int], complex],
        *,
        j: int,
        term: float,
        log_moneyness: float,
    ) -> None:
        self._model: _Parameters = model
        self._add_on_term: Callable[[float, float, int], complex] = add_on_term
        self._j: int = j
        self._term: float = term
        self._log_moneyness: float = log_moneyness
        self._t0: float = model.kappa - (model.rho * model.sigma if j == 1 else 0.0)
        self._b: int = 0
        self._g_km1: float = 0.0

    def __call__(self, phi: float) -> float:
        model = self._model
        term = self._term
        sigma2 = model.sigma * model.sigma

        t1 = complex(self._t0, -model.rho * model.sigma * phi)
        d = cmath.sqrt(t1 * t1 - sigma2 * phi * complex(-phi, 1.0 if self._j == 1 else -1.0))
        if phi == 0.0 or t1 == d:  # 0/0 in C++
            return math.nan
        ex = cmath.exp(-d * term)
        p = (t1 + d) / (t1 - d)

        e = log(abs(p)) + (d * term).real
        if e < 0.0 or ieee.exp(-e) > QL_EPSILON:
            g = cmath.log((1.0 - p / ex) / (1.0 - p))
        else:
            # The exponential is too large for the formula above.
            g = d * term + cmath.log(p / (p - 1.0))
            if g.imag > math.pi or g.imag <= -math.pi:
                im = ieee.fmod(g.imag, 2 * math.pi)
                if im > math.pi:
                    im -= 2 * math.pi
                elif im <= -math.pi:
                    im += 2 * math.pi
                g = complex(g.real, im)

        change = g.imag - self._g_km1
        if change <= -math.pi:
            self._b += 1
        elif change > math.pi:
            self._b -= 1
        self._g_km1 = g.imag
        g += complex(0.0, 2 * self._b * math.pi)

        return (
            cmath.exp(
                model.v0 * (t1 + d) * (ex - 1.0) / (sigma2 * (ex - p))
                + (model.kappa * model.theta) / sigma2 * ((t1 + d) * term - 2.0 * g)
                + complex(0.0, phi * self._log_moneyness)
                + self._add_on_term(phi, term, self._j)
            ).imag
            / phi
        )


class OptimalAlpha:
    """The contour shift ``alpha`` that keeps the integrand of the engine small.

    # C++ parity: ``class AnalyticHestonEngine::OptimalAlpha`` (analytichestonengine.hpp:221-247,
    # .cpp:298-447). See L. Andersen and M. Lake, Robust High-Precision Option Pricing by Fourier
    # Transforms: Contour Deformations and Double-Exponential Quadrature.
    """

    __slots__ = (
        "_engine",
        "_eps",
        "_evaluations",
        "_fwd",
        "_kappa",
        "_km",
        "_kp",
        "_rho",
        "_sigma",
        "_t",
        "_theta",
    )

    def __init__(self, t: float, engine: AnalyticHestonEngine) -> None:
        model = engine.model()
        process = model.process()
        self._t: float = t
        self._fwd: float = (
            process.s0().value()
            * process.dividend_yield().discount(t)
            / process.risk_free_rate().discount(t)
        )
        self._kappa: float = model.kappa()
        self._theta: float = model.theta()
        self._sigma: float = model.sigma()
        self._rho: float = model.rho()
        self._eps: float = 2.0**-26
        self._engine: AnalyticHestonEngine = engine
        self._evaluations: int = 0
        self._km: float = self.k(0.0, -1)
        self._kp: float = self.k(0.0, 1)

    def __call__(self, strike: float) -> float:
        """The better one of the two minima, or -0.5 when one of them does not exist."""
        try:
            minus_one = self.alpha_smaller_minus_one(strike)
            greater_zero = self.alpha_greater_zero(strike)
        except LibraryException:
            return -0.5
        return minus_one[0] if minus_one[1] < greater_zero[1] else greater_zero[0]

    def _critical_moment(self, guess: float, lower: float, upper: float) -> float:
        """The moment that is infinite from time ``t`` on."""
        return Brent().solve(
            lambda k: self.m(k) - self._t, self._eps, guess, lower, upper
        )

    def alpha_max(self, strike: float) -> float:
        """The largest ``alpha`` with a finite integrand."""
        del strike  # unused in C++ too
        eps = 1e-8
        kp = self._kp
        adx = self._kappa - self._sigma * self._rho
        if adx > 0.0:
            bound = self.k(2 * math.pi, 1)
        elif adx == 0.0 or self._t < -2 / (self._kappa - self._sigma * self._rho * kp):
            bound = self.k(math.pi, 1)
        else:
            bound = None

        if bound is not None:
            k = self._critical_moment(0.5 * (kp + bound), (1 + eps) * kp, (1 - eps) * bound)
        else:
            k = self._critical_moment(0.5 * (1.0 + kp), 1 + eps, (1 - eps) * kp)
        alpha = k - 1.0
        qassert.require(alpha >= 0.0, "alpha max must be larger than zero")
        return alpha

    def alpha_min(self, strike: float) -> float:
        """The smallest ``alpha`` with a finite integrand."""
        del strike  # unused in C++ too
        bound = self.k(2 * math.pi, -1)
        alpha = (
            self._critical_moment(
                0.5 * (bound + self._km), (1 - 1e-8) * bound, (1 + 1e-8) * self._km
            )
            - 1.0
        )
        qassert.require(alpha <= -1.0, "alpha min must be smaller than minus one")
        return alpha

    def alpha_greater_zero(self, strike: float) -> tuple[float, float]:
        """The best positive ``alpha``, and the log of the integrand there."""
        alpha_max = self.alpha_max(strike)
        return self._find_minima(self._eps, max(2 * self._eps, (1.0 - 1e-6) * alpha_max), strike)

    def alpha_smaller_minus_one(self, strike: float) -> tuple[float, float]:
        """The best ``alpha`` below minus one, and the log of the integrand there."""
        alpha_min = self.alpha_min(strike)
        return self._find_minima(
            min(-1.0 - 1e-6, -1.0 + (1.0 - 1e-6) * (alpha_min + 1.0)), -1.0 - self._eps, strike
        )

    def number_of_evaluations(self) -> int:
        """How often the characteristic function was evaluated so far."""
        return self._evaluations

    def _find_minima(self, lower: float, upper: float, strike: float) -> tuple[float, float]:
        freq = ieee.log(self._fwd / strike)

        def log_integrand(alpha: float) -> float:
            self._evaluations += 1
            return (
                self._engine.ln_ch_f(complex(0.0, -(alpha + 1)), self._t).real
                - log(alpha * (alpha + 1))
                + alpha * freq
            )

        return brent_find_minima(log_integrand, lower, upper, 26)

    def m(self, k: float) -> float:
        """The time at which the moment ``k`` of the spot becomes infinite."""
        beta = self._kappa - self._sigma * self._rho * k
        d2 = beta * beta - self._sigma * self._sigma * k * (k - 1)
        if self._km <= k <= self._kp:
            d = sqrt(d2)
            return divide(log(divide(beta - d, beta + d)), d)
        d = sqrt(-d2)
        return divide(2, d) * ((math.pi if beta > 0.0 else 0.0) - math.atan(divide(d, beta)))

    def k(self, x: float, sgn: int) -> float:
        """The moment at which ``t`` times the imaginary root of the variance equation is ``x``."""
        a = self._sigma - 2 * self._rho * self._kappa
        b = 1 - self._rho * self._rho
        return (
            a
            + sgn
            * ieee.sqrt(a * a + 4 * (self._kappa * self._kappa + x * x / (self._t * self._t)) * b)
        ) / (2 * self._sigma * b)


class AnalyticHestonEngine(GenericEngine[OptionArguments, OneAssetOptionResults]):
    """Analytic Heston engine via Fourier transform.

    # C++ parity: ``class AnalyticHestonEngine`` in
    # ql/pricingengines/vanilla/analytichestonengine.hpp:92-197.
    """

    # C++ spelling: AnalyticHestonEngine::Integration / ::AP_Helper /
    # ::Gatheral, ::OptimalCV, ...
    Integration = Integration
    AP_Helper = AP_Helper
    OptimalAlpha = OptimalAlpha
    Gatheral = ComplexLogFormula.Gatheral
    BranchCorrection = ComplexLogFormula.BranchCorrection
    AndersenPiterbarg = ComplexLogFormula.AndersenPiterbarg
    AndersenPiterbargOptCV = ComplexLogFormula.AndersenPiterbargOptCV
    AsymptoticChF = ComplexLogFormula.AsymptoticChF
    AngledContour = ComplexLogFormula.AngledContour
    AngledContourNoCV = ComplexLogFormula.AngledContourNoCV
    OptimalCV = ComplexLogFormula.OptimalCV

    def __init__(
        self,
        model: HestonModel,
        integration_order: int = 144,
    ) -> None:
        """Construct with Gauss-Laguerre quadrature of ``integration_order``.

        # C++ parity: ``AnalyticHestonEngine(model, integrationOrder = 144)``
        # (analytichestonengine.cpp:578-590) — cpxLog = OptimalCV,
        # andersenPiterbargEpsilon = Null<Real>(), alpha = -0.5.
        """
        super().__init__(OptionArguments(), OneAssetOptionResults())
        self._model: HestonModel = model
        self._integration_order: int = integration_order
        self._evaluations: int = 0
        self._cpx_log: ComplexLogFormula = ComplexLogFormula.OptimalCV
        self._integration: Integration = Integration.gauss_laguerre(integration_order)
        # C++ leaves this at ``Null<Real>()`` here, and that is a usable value,
        # not a "not set" marker: the paired Gauss-Laguerre integration never
        # asks for an upper bound, so the epsilon is computed and discarded.
        self._andersen_piterbarg_epsilon: float = _NULL_REAL
        self._alpha: float = -0.5
        model.register_with(self)

    @classmethod
    def with_lobatto(
        cls, model: HestonModel, rel_tolerance: float, max_evaluations: int
    ) -> AnalyticHestonEngine:
        """Adaptive Gauss-Lobatto quadrature.

        # C++ parity: ``AnalyticHestonEngine(model, relTolerance,
        # maxEvaluations)`` (.cpp:673-685) — cpxLog = OptimalCV,
        # andersenPiterbargEpsilon = 1e-40.
        """
        engine = cls(model)
        engine._integration = Integration.gauss_lobatto(rel_tolerance, None, max_evaluations)
        engine._andersen_piterbarg_epsilon = 1e-40
        return engine

    @classmethod
    def with_integration(
        cls,
        model: HestonModel,
        cpx_log: ComplexLogFormula,
        integration: Integration,
        andersen_piterbarg_epsilon: float = 1e-25,
        alpha: float = -0.5,
    ) -> AnalyticHestonEngine:
        """Full control over the Fourier integration algorithm.

        # C++ parity: ``AnalyticHestonEngine(model, cpxLog, itg,
        # andersenPiterbargEpsilon = 1e-25, alpha = -0.5)`` (.cpp:687-705).
        """
        qassert.require(
            cpx_log != ComplexLogFormula.BranchCorrection
            or not integration.is_adaptive_integration(),
            "Branch correction does not work in conjunction with adaptive integration methods",
        )
        engine = cls(model)
        engine._cpx_log = cpx_log
        engine._integration = integration
        engine._andersen_piterbarg_epsilon = andersen_piterbarg_epsilon
        engine._alpha = alpha
        return engine

    # --- inspectors -----------------------------------------------------

    def model(self) -> HestonModel:
        """The underlying HestonModel."""
        return self._model

    def number_of_evaluations(self) -> int:
        """# C++ parity: ``AnalyticHestonEngine::numberOfEvaluations`` (.cpp:721-723)."""
        return self._evaluations

    @staticmethod
    def optimal_control_variate(
        t: float, v0: float, kappa: float, theta: float, sigma: float, rho: float
    ) -> ComplexLogFormula:
        """Pick the better control variate for these parameters.

        # C++ parity: ``AnalyticHestonEngine::optimalControlVariate``
        # (.cpp:707-719) — three conditions, ALL of which must hold for
        # ``AsymptoticChF``; otherwise ``AngledContour``.
        """
        if (
            t > 0.15
            and (v0 + t * kappa * theta) / sigma * ieee.sqrt(1 - rho * rho) < 0.15
            and (
                (kappa - 0.5 * rho * sigma) * (v0 + t * kappa * theta)
                + kappa * theta * ieee.log(4 * (1 - rho * rho))
            )
            / (sigma * sigma)
            < 0.1
        ):
            return ComplexLogFormula.AsymptoticChF
        return ComplexLogFormula.AngledContour

    # --- characteristic function ------------------------------------------

    def ch_f(self, z: complex, t: float) -> complex:
        """Normalized characteristic function.

        # C++ parity: ``AnalyticHestonEngine::chF`` (.cpp:578-619). For a small
        # ``sigma`` with a non-tiny ``kappa`` the exponential form is replaced
        # by a second-order expansion in ``sigma`` — a port that always calls
        # ``exp(lnChF(...))`` silently loses that branch.
        """
        model = self._model
        if model.sigma() > 1e-6 or model.kappa() < 1e-8:
            return cmath.exp(self._ln_ch_f_at(t)(z))

        kappa = model.kappa()
        sigma = model.sigma()
        theta = model.theta()
        rho = model.rho()
        v0 = model.v0()
        sigma2 = sigma * sigma

        kt = kappa * t
        ekt = ieee.exp(kt)
        e2kt = ieee.exp(2 * kt)
        rho2 = rho * rho
        zpi = z + 1j

        return (
            cmath.exp(-(((theta - v0 + ekt * ((-1 + kt) * theta + v0)) * z * zpi) / ekt) / (2.0 * kappa))
            + (
                cmath.exp(
                    -kt
                    - ((theta - v0 + ekt * ((-1 + kt) * theta + v0)) * z * zpi) / (2.0 * ekt * kappa)
                )
                * rho
                * (2 * theta + kt * theta - v0 - kt * v0 + ekt * ((-2 + kt) * theta + v0))
                * (1.0 - complex(-z.imag, z.real))
                * z
                * z
            )
            / (2.0 * kappa * kappa)
            * sigma
            + (
                cmath.exp(
                    -2 * kt
                    - ((theta - v0 + ekt * ((-1 + kt) * theta + v0)) * z * zpi) / (2.0 * ekt * kappa)
                )
                * z
                * z
                * zpi
                * (
                    -2
                    * rho2
                    * ieee.power(2 * theta + kt * theta - v0 - kt * v0 + ekt * ((-2 + kt) * theta + v0), 2.0)
                    * z
                    * z
                    * zpi
                    + 2
                    * kappa
                    * v0
                    * (
                        -zpi
                        + e2kt * (zpi + 4 * rho2 * z)
                        - 2 * ekt * (2 * rho2 * z + kt * (zpi + rho2 * (2 + kt) * z))
                    )
                    + kappa
                    * theta
                    * (
                        zpi
                        + e2kt * (-5.0 * zpi - 24 * rho2 * z + 2 * kt * (zpi + 4 * rho2 * z))
                        + 4 * ekt * (zpi + 6 * rho2 * z + kt * (zpi + rho2 * (4 + kt) * z))
                    )
                )
            )
            / (16.0 * ieee.power(kappa * kappa, 2.0))
            * sigma2
        )

    def ln_ch_f(self, z: complex, t: float) -> complex:
        """Log of the normalized characteristic function.

        # C++ parity: ``AnalyticHestonEngine::lnChF`` (.cpp:621-657) — the
        # Andersen-Lake cancellation-avoiding rewrite of ``g - D``, plus the
        # complex ``expm1`` / ``log1p`` from ql/math/expm1.hpp.
        """
        return self._ln_ch_f_at(t)(z)

    def ch_f_at(self, t: float) -> Callable[[complex], complex]:
        """:meth:`ch_f` at one time, for the many points of an integral: the parameters of the model are read once."""
        model = self._model
        if model.sigma() > 1e-6 or model.kappa() < 1e-8:
            ln_ch_f = self._ln_ch_f_at(t)
            return lambda z: cmath.exp(ln_ch_f(z))
        return lambda z: self.ch_f(z, t)

    def _ln_ch_f_at(self, t: float) -> Callable[[complex], complex]:
        model = self._model
        kappa = model.kappa()
        sigma = model.sigma()
        theta = model.theta()
        rho = model.rho()
        v0 = model.v0()
        sigma2 = sigma * sigma
        minus_sigma2 = -sigma2
        rho_sigma = rho * sigma
        scale = ieee.divide(kappa * theta, sigma2)

        def ln_ch_f(z: complex) -> complex:
            x, y = z.real, z.imag
            g = kappa + rho_sigma * complex(y, -x)
            d = cmath.sqrt(g * g + (z * z + complex(-y, x)) * sigma2)

            # C++ parity: .cpp:638-642 — reduce cancellation, see Andersen & Lake.
            r = g - d
            if g.real * d.real + g.imag * d.imag > 0.0:
                r = minus_sigma2 * z * complex(x, y + 1) / (g + d)

            y_t = expm1(-d * t) / (2.0 * d) if (d.real != 0.0 or d.imag != 0.0) else complex(-0.5 * t, 0.0)

            a = scale * (r * t - 2.0 * log1p(-r * y_t))
            b = z * complex(x, y + 1) * y_t / (1.0 - r * y_t)
            return a + v0 * b

        return ln_ch_f

    # --- Fj integrand -------------------------------------------------------

    def add_on_term(self, phi: float, t: float, j: int) -> complex:
        """Sub-engine hook: extra term in the log characteristic function.

        # C++ parity: ``AnalyticHestonEngine::addOnTerm``
        # (analytichestonengine.hpp:250-253) — inline default returning
        # ``complex<Real>(0, 0)``. ``BatesEngine`` and friends override it.
        """
        del phi, t, j  # default is parameter-independent
        return 0 + 0j

    @staticmethod
    def _fj(
        phi: float,
        *,
        model: _Parameters,
        add_on_term: Callable[[float, float, int], complex],
        j: int,
        term: float,
        spot: float,
        strike: float,
        ratio: float,
    ) -> float:
        """Gatheral integrand of v1.44.1 analytichestonengine.cpp."""
        kappa, theta, sigma, v0, rho = model
        x = ieee.log(spot)
        sx = ieee.log(strike)
        dd = x - ieee.log(ratio)
        sigma2 = sigma * sigma
        rsigma = rho * sigma
        t0 = kappa - (rsigma if j == 1 else 0.0)

        rpsig = rsigma * phi
        t1 = complex(t0, -rpsig)
        sgn = 1.0 if j == 1 else -1.0
        d = cmath.sqrt(t1 * t1 - sigma2 * phi * complex(-phi, sgn))
        ex = cmath.exp(-d * term)

        add_on = add_on_term(phi, term, j)

        if phi != 0.0:
            if sigma > 1e-5:
                p = (t1 - d) / (t1 + d)
                g = cmath.log((1.0 - p * ex) / (1.0 - p))
                arg = (
                    v0 * (t1 - d) * (1.0 - ex) / (sigma2 * (1.0 - ex * p))
                    + (kappa * theta) / sigma2 * ((t1 - d) * term - 2.0 * g)
                    + complex(0.0, phi * (dd - sx))
                    + add_on
                )
                return cmath.exp(arg).imag / phi
            # v1.44.1 analytichestonengine.cpp:126-137. At zero sigma the
            # expansion still divides the complex zero g by sigma squared.
            td = phi / (2.0 * t1) * complex(-phi, sgn)
            p = td * sigma2 / (t1 + d)
            g = p * (1.0 - ex)
            scaled_g = 2.0 * g / sigma2 if sigma2 != 0.0 else complex(math.nan, math.nan)
            arg = (
                v0 * td * (1.0 - ex) / (1.0 - p * ex)
                + (kappa * theta) * (td * term - scaled_g)
                + complex(0.0, phi * (dd - sx))
                + add_on
            )
            return cmath.exp(arg).imag / phi

        # C++ parity: .cpp:221-242 — l'Hospital limit at phi == 0.
        if j == 1:
            kmr = rsigma - kappa
            if abs(kmr) > 1e-7:
                return (
                    dd
                    - sx
                    + (ieee.exp(kmr * term) * kappa * theta - kappa * theta * (kmr * term + 1.0))
                    / (2 * kmr * kmr)
                    - v0 * (1.0 - ieee.exp(kmr * term)) / (2.0 * kmr)
                )
            # kappa == rho*sigma — series expansion.
            return dd - sx + 0.25 * kappa * theta * term * term + 0.5 * v0 * term
        return (
            dd
            - sx
            - (ieee.exp(-kappa * term) * kappa * theta + kappa * theta * (kappa * term - 1.0))
            / (2 * kappa * kappa)
            - v0 * (1.0 - ieee.exp(-kappa * term)) / (2 * kappa)
        )

    # --- pricing ---------------------------------------------------------

    @staticmethod
    def _classic_price(
        dr: float, dd: float, df: float, spot: float, strike: float, maturity: float,
        model: _Parameters, payoff: TypePayoff, integration: Integration,
        formula: ComplexLogFormula, add_on_term: Callable[[float, float, int], complex],
    ) -> tuple[float, int]:
        kappa, theta, sigma, v0, rho = model
        c_inf = min(0.2, max(0.0001, divide(ieee.sqrt(1.0 - rho * rho), sigma))) * (
            v0 + kappa * theta * maturity
        )

        def make(j: int) -> Callable[[float], float]:
            if formula == ComplexLogFormula.BranchCorrection:
                return _BranchCorrectedFj(
                    model,
                    add_on_term,
                    j=j,
                    term=maturity,
                    log_moneyness=ieee.log(spot) - ieee.log(df) - ieee.log(strike),
                )

            def g(phi: float) -> float:
                return AnalyticHestonEngine._fj(
                    phi, model=model, add_on_term=add_on_term, j=j, term=maturity, spot=spot, strike=strike, ratio=df
                )

            return g

        p1 = integration.calculate(c_inf, make(1)) / math.pi
        evaluations = integration.number_of_evaluations()
        p2 = integration.calculate(c_inf, make(2)) / math.pi
        evaluations += integration.number_of_evaluations()

        if payoff.option_type() == OptionType.Call:
            return spot * dd * (p1 + 0.5) - strike * dr * (p2 + 0.5), evaluations
        if payoff.option_type() == OptionType.Put:
            return spot * dd * (p1 - 0.5) - strike * dr * (p2 - 0.5), evaluations
        raise LibraryException("unknown option type")

    @staticmethod
    def do_calculation(
        risk_free_discount: float,
        dividend_discount: float,
        spot_price: float,
        strike_price: float,
        term: float,
        kappa: float,
        theta: float,
        sigma: float,
        v0: float,
        rho: float,
        payoff: TypePayoff,
        integration: Integration,
        cpx_log: ComplexLogFormula,
        engine: AnalyticHestonEngine | None,
    ) -> tuple[float, int]:
        """Return price and evaluation count as in the deprecated v1.44.1 static interface."""
        ratio = risk_free_discount / dividend_discount
        if cpx_log in (ComplexLogFormula.Gatheral, ComplexLogFormula.BranchCorrection):
            return AnalyticHestonEngine._classic_price(
                risk_free_discount, dividend_discount, ratio, spot_price, strike_price, term,
                _Parameters(kappa, theta, sigma, v0, rho), payoff, integration, cpx_log,
                engine.add_on_term if engine is not None else lambda phi, t, j: 0j,
            )

        # v1.44.1 analytichestonengine.cpp:845-889 uses the supplied parameters
        # for the integration bounds, but the engine model for the control variate.
        if cpx_log not in (
            ComplexLogFormula.AndersenPiterbarg, ComplexLogFormula.AndersenPiterbargOptCV,
            ComplexLogFormula.AsymptoticChF, ComplexLogFormula.OptimalCV,
        ):
            raise LibraryException("unknown complex log formula")
        if engine is None:
            raise LibraryException("pricing engine required")
        c_inf = ieee.sqrt(1.0 - rho * rho) * (v0 + kappa * theta * term) / sigma
        fwd = spot_price / ratio
        scale = ieee.sqrt(strike_price * fwd)
        epsilon = divide(engine._andersen_piterbarg_epsilon * math.pi, scale * risk_free_discount)

        def upper_bound() -> float:
            return Integration.andersen_piterbarg_integration_limit(c_inf, epsilon, v0, term)

        formula = (
            AnalyticHestonEngine.optimal_control_variate(term, v0, kappa, theta, sigma, rho)
            if cpx_log == ComplexLogFormula.OptimalCV else cpx_log
        )
        helper = AP_Helper(term, fwd, strike_price, formula, engine)
        cv = helper.control_variate_value()
        value = cv + integration.calculate(c_inf, helper, upper_bound) * scale / math.pi
        if payoff.option_type() == OptionType.Put:
            value -= fwd - strike_price
        elif payoff.option_type() != OptionType.Call:
            raise LibraryException("unknown option type")
        return value * risk_free_discount, integration.number_of_evaluations()

    def price_vanilla_payoff(
        self,
        *,
        payoff: PlainVanillaPayoff,
        maturity: float,
        fwd: float | None = None,
    ) -> float:
        """Closed-form price of a European vanilla under Heston.

        # C++ parity: ``AnalyticHestonEngine::priceVanillaPayoff`` (.cpp:725-859)
        # — a PUBLIC member there, and public here: ``HestonBlackVolSurface``
        # prices through it without going near the arguments/results protocol.
        """
        model = self._model
        process = model.process()
        spot = process.s0().value()
        qassert.require(spot > 0.0, "negative or null underlying given")

        dr = process.risk_free_rate().discount(maturity)
        if fwd is None:
            fwd = spot * process.dividend_yield().discount(maturity) / dr

        strike = payoff.strike()
        # C++ parity: .cpp:761-762 — df is the spot/forward ratio, dd the
        # dividend discount recovered from it.
        df = spot / fwd
        dd = dr / df

        kappa = model.kappa()
        sigma = model.sigma()
        theta = model.theta()
        rho = model.rho()
        v0 = model.v0()

        self._evaluations = 0

        if self._cpx_log in (ComplexLogFormula.Gatheral, ComplexLogFormula.BranchCorrection):
            value, self._evaluations = self._classic_price(
                dr, dd, df, spot, strike, maturity, _Parameters(kappa, theta, sigma, v0, rho),
                payoff, self._integration, self._cpx_log, self.add_on_term,
            )
            return value

        qassert.require(self._cpx_log in ComplexLogFormula, "unknown complex log formula")

        # C++ parity: .cpp:803-853 — the control-variate family.
        c_inf = ieee.sqrt(1.0 - rho * rho) * (v0 + kappa * theta * maturity) / sigma
        epsilon = divide(self._andersen_piterbarg_epsilon * math.pi, ieee.sqrt(strike * fwd) * dr)

        def u_m() -> float:
            return Integration.andersen_piterbarg_integration_limit(
                c_inf, epsilon, v0, maturity
            )

        final_log = (
            self.optimal_control_variate(maturity, v0, kappa, theta, sigma, rho)
            if self._cpx_log == ComplexLogFormula.OptimalCV
            else self._cpx_log
        )

        cv_helper = AP_Helper(maturity, fwd, strike, final_log, self, self._alpha)
        cv_value = cv_helper.control_variate_value()

        v_avg = ieee.divide((1 - ieee.exp(-kappa * maturity)) * (v0 - theta), kappa * maturity) + theta
        # C++ parity: .cpp:832-834 — note the test is on the ENGINE's cpxLog_,
        # not on the resolved `final_log`.
        scaling_factor = (
            max(0.25, min(1000.0, ieee.divide(0.25, ieee.sqrt(0.5 * v_avg * maturity))))
            if self._cpx_log not in (ComplexLogFormula.OptimalCV, ComplexLogFormula.AsymptoticChF)
            else 1.0
        )

        h_cv = (
            fwd
            / math.pi
            * self._integration.calculate(c_inf, cv_helper, u_m, scaling_factor)
        )
        self._evaluations += self._integration.number_of_evaluations()

        if payoff.option_type() == OptionType.Call:
            return (cv_value + h_cv) * dr
        if payoff.option_type() == OptionType.Put:
            return (cv_value + h_cv - (fwd - strike)) * dr
        raise LibraryException("unknown option type")

    def price_vanilla_payoff_at_date(
        self, payoff: PlainVanillaPayoff, maturity: Date
    ) -> float:
        """Price at an exercise ``Date`` rather than a year fraction.

        # C++ parity: the ``(payoff, const Date&)`` overload of
        # ``priceVanillaPayoff`` (.cpp:725-735).
        """
        process = self._model.process()
        fwd = (
            process.s0().value()
            * process.dividend_yield().discount(maturity)
            / process.risk_free_rate().discount(maturity)
        )
        return self.price_vanilla_payoff(
            payoff=payoff, maturity=process.time(maturity), fwd=fwd
        )

    def calculate(self) -> None:
        """Fill ``results.value`` for a European vanilla.

        # C++ parity: ``AnalyticHestonEngine::calculate`` (.cpp:861-875).
        """
        args = self._arguments
        results = self._results

        qassert.require(args.exercise is not None, "no exercise given")
        qassert.require(args.payoff is not None, "no payoff given")
        assert args.exercise is not None
        assert args.payoff is not None

        qassert.require(
            args.exercise.type() == Exercise.Type.European,
            "not an European option",
        )
        qassert.require(
            isinstance(args.payoff, PlainVanillaPayoff),
            "non plain vanilla payoff given",
        )
        assert isinstance(args.payoff, PlainVanillaPayoff)
        payoff: PlainVanillaPayoff = args.payoff

        results.reset()
        results.value = self.price_vanilla_payoff_at_date(payoff, args.exercise.last_date())

    def update(self) -> None:
        """Observer.update — model parameters or curves changed."""
        self.notify_observers()


__all__ = ["AP_Helper", "AnalyticHestonEngine", "ComplexLogFormula", "Integration", "OptimalAlpha"]
