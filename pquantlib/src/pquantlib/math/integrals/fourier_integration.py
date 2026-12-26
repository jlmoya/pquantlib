"""Integration of the transform of a payoff with a characteristic function.

# C++ parity: ql/math/integrals/fourierintegration.{hpp,cpp} (v1.44.1).

``AnalyticHestonEngine`` keeps the older name ``Integration`` for this class.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from functools import lru_cache
from typing import Final

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.math import ieee
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.integrals.discrete_integrals import (
    DiscreteSimpsonIntegrator,
    DiscreteTrapezoidIntegrator,
)
from pquantlib.math.integrals.exp_sinh_integral import ExpSinhIntegral
from pquantlib.math.integrals.gaussian_quadrature import (
    GaussChebyshev2ndIntegration,
    GaussChebyshevIntegration,
    GaussianQuadrature,
    GaussLaguerreIntegration,
    GaussLegendreIntegration,
)
from pquantlib.math.integrals.integrator import Integrator
from pquantlib.math.integrals.kronrod import GaussKronrodAdaptive
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.math.integrals.simpson import SimpsonIntegral
from pquantlib.math.integrals.tanh_sinh_integral import TanhSinhIntegral
from pquantlib.math.integrals.trapezoid import TrapezoidIntegral
from pquantlib.math.solvers1d.brent import Brent

#: C++ ``Null<Real>()`` == ``std::numeric_limits<float>::max()`` (ql/utilities/null.hpp), not ``QL_MAX_REAL``.
_NULL_REAL: Final[float] = 3.4028234663852886e38


class _Algorithm(IntEnum):
    """# C++ parity: ``FourierIntegration::Algorithm`` (hpp:98-103)."""

    GaussLobatto = 0
    GaussKronrod = 1
    Simpson = 2
    Trapezoid = 3
    DiscreteTrapezoid = 4
    DiscreteSimpson = 5
    GaussLaguerre = 6
    GaussLegendre = 7
    GaussChebyshev = 8
    GaussChebyshev2nd = 9
    ExpSinh = 10
    TanhSinh = 11


def _integrand1(c_inf: float, f: Callable[[float], float]) -> Callable[[float], float]:
    """# C++ parity: anonymous-namespace ``integrand1`` (fourierintegration.cpp:39-51)."""

    def g(x: float) -> float:
        if (1.0 - x) * c_inf > QL_EPSILON:
            return f(-ieee.log(0.5 - 0.5 * x) / c_inf) / ((1.0 - x) * c_inf)
        return 0.0

    return g


def _integrand2(c_inf: float, f: Callable[[float], float]) -> Callable[[float], float]:
    """# C++ parity: anonymous-namespace ``integrand2`` (fourierintegration.cpp:53-66)."""

    def g(x: float) -> float:
        if x * c_inf > QL_EPSILON:
            return f(-ieee.log(x) / c_inf) / (x * c_inf)
        return 0.0

    return g


def _integrand3(c_inf: float, f: Callable[[float], float]) -> Callable[[float], float]:
    """# C++ parity: anonymous-namespace ``integrand3`` (fourierintegration.cpp:68-76)."""
    inner = _integrand2(c_inf, f)

    def g(x: float) -> float:
        return inner(1.0 - x)

    return g


@lru_cache(maxsize=32)
def _gauss_rule(rule: Callable[[int], GaussianQuadrature], order: int) -> GaussianQuadrature:
    """The rule does not depend on the model, and engines are built by the hundred for one forward-starting option."""
    return rule(order)


class FourierIntegration:
    """Fourier integration for the engines that price with a characteristic function.

    # C++ parity: ``class FourierIntegration`` (fourierintegration.hpp:41-112, fourierintegration.cpp:113-287).

    It wraps a quadrature or an adaptive integrator together with the change of
    variables that maps the half-infinite range of the integral onto the domain
    of the algorithm. The decay rate ``c_inf`` of the characteristic function
    along the contour drives that mapping. It is constructed through the named
    factories only, as in C++, where the constructors are private.
    """

    __slots__ = ("_gaussian_quadrature", "_int_algo", "_integrator")

    def __init__(
        self,
        int_algo: _Algorithm,
        integrator: Integrator | None = None,
        gaussian_quadrature: GaussianQuadrature | None = None,
    ) -> None:
        """# C++ parity: the two private constructors (.cpp:113-119)."""
        self._int_algo: _Algorithm = int_algo
        self._integrator: Integrator | None = integrator
        self._gaussian_quadrature: GaussianQuadrature | None = gaussian_quadrature

    # --- non-adaptive factories -------------------------------------------

    @classmethod
    def gauss_laguerre(cls, integration_order: int = 128) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::gaussLaguerre`` (.cpp:151-155)."""
        qassert.require(
            integration_order <= 192, "maximum integraton order (192) exceeded"
        )
        return cls(
            _Algorithm.GaussLaguerre,
            gaussian_quadrature=_gauss_rule(GaussLaguerreIntegration, integration_order),
        )

    @classmethod
    def gauss_legendre(cls, integration_order: int = 128) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::gaussLegendre`` (.cpp:157-160)."""
        return cls(
            _Algorithm.GaussLegendre,
            gaussian_quadrature=_gauss_rule(GaussLegendreIntegration, integration_order),
        )

    @classmethod
    def gauss_chebyshev(cls, integration_order: int = 128) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::gaussChebyshev`` (.cpp:162-165)."""
        return cls(
            _Algorithm.GaussChebyshev,
            gaussian_quadrature=_gauss_rule(GaussChebyshevIntegration, integration_order),
        )

    @classmethod
    def gauss_chebyshev_2nd(cls, integration_order: int = 128) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::gaussChebyshev2nd`` (.cpp:167-170)."""
        return cls(
            _Algorithm.GaussChebyshev2nd,
            gaussian_quadrature=_gauss_rule(GaussChebyshev2ndIntegration, integration_order),
        )

    # --- adaptive factories ------------------------------------------------

    @classmethod
    def gauss_lobatto(
        cls,
        rel_tolerance: float | None,
        abs_tolerance: float | None,
        max_evaluations: int = 1000,
        use_convergence_estimate: bool = False,
    ) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::gaussLobatto`` (.cpp:121-128).

        ``None`` stands for C++'s ``Null<Real>()``, which every caller in
        the Heston engines passes as the *absolute* tolerance. It is
        translated to the sentinel's actual value rather than forwarded:
        ``Integrator.__init__`` evaluates ``absolute_accuracy > QL_EPSILON``,
        which raises ``TypeError`` on ``None``, and ``GaussLobattoIntegral``
        then selects ``min(absAccuracy, accuracy * relTolerance)`` — with
        ``Null<Real>()`` in that slot the relative criterion always wins, which
        is the behaviour C++ relies on.
        """
        return cls(
            _Algorithm.GaussLobatto,
            integrator=GaussLobattoIntegral(
                max_evaluations,
                _NULL_REAL if abs_tolerance is None else abs_tolerance,
                rel_tolerance,
                use_convergence_estimate,
            ),
        )

    @classmethod
    def gauss_kronrod(cls, abs_tolerance: float, max_evaluations: int = 1000) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::gaussKronrod`` (.cpp:130-135)."""
        return cls(
            _Algorithm.GaussKronrod,
            integrator=GaussKronrodAdaptive(abs_tolerance, max_evaluations),
        )

    @classmethod
    def simpson(cls, abs_tolerance: float, max_evaluations: int = 1000) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::simpson`` (.cpp:137-142)."""
        return cls(
            _Algorithm.Simpson,
            integrator=SimpsonIntegral(abs_tolerance, max_evaluations),
        )

    @classmethod
    def trapezoid(cls, abs_tolerance: float, max_evaluations: int = 1000) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::trapezoid`` (.cpp:144-149)."""
        return cls(
            _Algorithm.Trapezoid,
            integrator=TrapezoidIntegral(abs_tolerance, max_evaluations),
        )

    @classmethod
    def discrete_simpson(cls, evaluations: int = 1000) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::discreteSimpson`` (.cpp:172-175)."""
        return cls(
            _Algorithm.DiscreteSimpson,
            integrator=DiscreteSimpsonIntegrator(evaluations),
        )

    @classmethod
    def discrete_trapezoid(cls, evaluations: int = 1000) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::discreteTrapezoid`` (.cpp:177-180)."""
        return cls(
            _Algorithm.DiscreteTrapezoid,
            integrator=DiscreteTrapezoidIntegrator(evaluations),
        )

    @classmethod
    def exp_sinh(cls, rel_tolerance: float = 1e-8) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::expSinh`` (.cpp:182-185)."""
        return cls(_Algorithm.ExpSinh, integrator=ExpSinhIntegral(rel_tolerance))

    @classmethod
    def tanh_sinh(cls, rel_tolerance: float = 1e-8) -> FourierIntegration:
        """# C++ parity: ``FourierIntegration::tanhSinh`` (.cpp:187-190)."""
        return cls(_Algorithm.TanhSinh, integrator=TanhSinhIntegral(rel_tolerance))

    # --- inspectors ---------------------------------------------------------

    def number_of_evaluations(self) -> int:
        """# C++ parity: ``FourierIntegration::numberOfEvaluations`` (.cpp:192-200)."""
        if self._integrator is not None:
            return self._integrator.number_of_evaluations()
        if self._gaussian_quadrature is not None:
            return self._gaussian_quadrature.order()
        raise LibraryException("neither Integrator nor GaussianQuadrature given")

    def is_adaptive_integration(self) -> bool:
        """# C++ parity: ``FourierIntegration::isAdaptiveIntegration`` (.cpp:202-209)."""
        return self._int_algo in (
            _Algorithm.GaussLobatto,
            _Algorithm.GaussKronrod,
            _Algorithm.Simpson,
            _Algorithm.Trapezoid,
            _Algorithm.ExpSinh,
            _Algorithm.TanhSinh,
        )

    # --- the integral itself -------------------------------------------------

    def calculate(
        self,
        c_inf: float,
        f: Callable[[float], float],
        max_bound: Callable[[], float | None] | float | None = None,
        scaling: float = 1.0,
    ) -> float:
        """Integrate ``f`` over ``(0, inf)``.

        # C++ parity: ``FourierIntegration::calculate`` (.cpp:211-266). ``max_bound``
        # may be a callable (C++'s ``std::function<Real()>``), a plain float
        # (the second overload) or ``None`` (C++'s empty ``std::function``);
        # it is consulted ONLY by the adaptive and discrete algorithms —
        # Gauss-Laguerre ignores it entirely.
        #
        # The callable is invoked LAZILY, exactly where C++ invokes it: inside
        # ``if (maxBound && maxBound() != Null<Real>())``, i.e. only on the
        # branches that can use a finite bound. Evaluating it eagerly is not a
        # harmless reordering — for the control-variate formulas ``maxBound``
        # is ``andersenPiterbargIntegrationLimit``, which Brent-solves
        # ``-log(epsilon)/c_inf`` and throws outright when
        # ``andersenPiterbargEpsilon`` is left at its ``Null<Real>()`` default.
        # C++ reaches Gauss-Laguerre without ever calling it, so that default
        # is perfectly usable there; a port that calls it first turns the
        # library's default-constructed engine into an exception.
        """

        def bound() -> float | None:
            # C++ ``maxBound && maxBound() != Null<Real>()``.
            value = max_bound() if callable(max_bound) else max_bound
            return None if value is None or value == _NULL_REAL else value

        if self._int_algo == _Algorithm.GaussLaguerre:
            assert self._gaussian_quadrature is not None
            return self._gaussian_quadrature(f)
        if self._int_algo in (
            _Algorithm.GaussLegendre,
            _Algorithm.GaussChebyshev,
            _Algorithm.GaussChebyshev2nd,
        ):
            assert self._gaussian_quadrature is not None
            return self._gaussian_quadrature(_integrand1(c_inf, f))
        if self._int_algo == _Algorithm.ExpSinh:
            assert self._integrator is not None
            return scaling * self._integrator(lambda x: f(scaling * x), 0.0, QL_MAX_REAL)
        if self._int_algo == _Algorithm.TanhSinh:
            assert self._integrator is not None
            return self._integrator(f, 0.0, QL_MAX_REAL)
        if self._int_algo in (
            _Algorithm.Simpson,
            _Algorithm.Trapezoid,
            _Algorithm.GaussLobatto,
            _Algorithm.GaussKronrod,
        ):
            assert self._integrator is not None
            upper = bound()
            if upper is not None:
                return self._integrator(f, 0.0, upper)
            return self._integrator(_integrand2(c_inf, f), 0.0, 1.0)
        if self._int_algo in (_Algorithm.DiscreteTrapezoid, _Algorithm.DiscreteSimpson):
            assert self._integrator is not None
            upper = bound()
            if upper is not None:
                return self._integrator(f, 0.0, upper)
            return self._integrator(_integrand3(c_inf, f), 0.0, 1.0)
        raise LibraryException("unknwon integration algorithm")

    @staticmethod
    def andersen_piterbarg_integration_limit(
        c_inf: float, epsilon: float, v0: float, t: float
    ) -> float:
        """Upper integration bound for the Andersen-Piterbarg forms.

        # C++ parity: ``FourierIntegration::andersenPiterbargIntegrationLimit``
        # (.cpp:268-287). Two Brent solves; the second is allowed to fail and
        # its failure falls back to the first root, exactly as in C++.
        """
        log_epsilon = ieee.log(epsilon)

        def u_max(u: float) -> float:
            # C++ parity: anonymous-namespace ``u_Max`` (.cpp:78-92).
            return c_inf * u + ieee.log(u) + log_epsilon

        u_max_guess = ieee.divide(-ieee.log(epsilon), c_inf)
        u_max_step = 0.1 * u_max_guess
        root = Brent().solve(u_max, QL_EPSILON * u_max_guess, u_max_guess, u_max_step)

        v0t2 = 0.5 * v0 * t

        def u_hat_max(u: float) -> float:
            # C++ parity: anonymous-namespace ``uHat_Max`` (.cpp:95-109).
            return v0t2 * u * u + ieee.log(u) + log_epsilon

        try:
            u_hat_guess = ieee.sqrt(ieee.divide(-ieee.log(epsilon), v0t2))
            u_hat = Brent().solve(
                u_hat_max, QL_EPSILON * u_hat_guess, u_hat_guess, 0.001 * u_hat_guess
            )
        except LibraryException:
            return root
        return max(root, u_hat)


__all__ = ["FourierIntegration"]
