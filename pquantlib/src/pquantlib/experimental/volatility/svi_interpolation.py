"""SVI (Stochastic-Volatility-Inspired) raw parameterization + fit.

# C++ parity: ql/experimental/volatility/sviinterpolation.hpp (v1.43).

Gatheral's raw SVI total-variance slice:

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))

where ``k = log(strike / forward)`` is the log-moneyness and ``w`` is
the total implied variance. The Black (lognormal) volatility is then
``sqrt(max(0, w / tau))``.

:func:`svi_volatility` evaluates the raw slice directly (no fitting).
:class:`SviSpecs` is the model policy, :class:`SviInterpolation` the
calibration of :class:`XabrInterpolation` with that policy, and
:class:`Svi` the interpolation factory/traits class.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.ieee import sqrt
from pquantlib.math.interpolations.sabr_interpolation import NULL_REAL, as_null
from pquantlib.math.interpolations.xabr_interpolation import XabrInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.pricingengines.black_formula import black_formula_std_dev_derivative

if TYPE_CHECKING:  # pragma: no cover - import cycle broken at runtime
    from pquantlib.experimental.volatility.svi_smile_section import SviSmileSection


def check_svi_parameters(
    a: float,
    b: float,
    sigma: float,
    rho: float,
    m: float,
    tte: float,
) -> None:
    """Validate raw-SVI no-arbitrage parameter constraints.

    # C++ parity: ``detail::checkSviParameters`` (sviinterpolation.hpp:35-47).
    """
    qassert.require(b >= 0.0, f"b ({b:g}) must be non negative")
    qassert.require(abs(rho) < 1.0, f"rho ({rho:g}) must be in (-1,1)")
    qassert.require(sigma > 0.0, f"sigma ({sigma:g}) must be positive")
    qassert.require(
        a + b * sigma * ieee.sqrt(1.0 - rho * rho) >= 0.0,
        f"a + b sigma sqrt(1-rho^2) (a={a:g}, b={b:g}, sigma={sigma:g}, "
        f"rho={rho:g}) must be non negative",
    )
    qassert.require(
        b * (1.0 + abs(rho)) <= 4.0,
        f"b(1+|rho|) must be less than or equal to 4, (b={b:g}, rho={rho:g})",
    )


def svi_total_variance(
    a: float,
    b: float,
    sigma: float,
    rho: float,
    m: float,
    k: float,
) -> float:
    """Raw-SVI total variance at log-moneyness ``k``.

    # C++ parity: ``detail::sviTotalVariance`` (sviinterpolation.hpp:49-53).
    """
    return a + b * (rho * (k - m) + ieee.sqrt((k - m) * (k - m) + sigma * sigma))


def svi_volatility(
    strike: float,
    forward: float,
    expiry: float,
    a: float,
    b: float,
    sigma: float,
    rho: float,
    m: float,
) -> float:
    """Raw-SVI Black (lognormal) volatility at ``strike``.

    # C++ parity: ``SviSmileSection::volatilityImpl``
    # (svismilesection.cpp:48-55) — log-moneyness against the forward,
    # raw SVI total variance, then ``sqrt(max(0, w / tau))``.

    Args:
        strike: option strike (clamped to ``>= 1e-6`` as in C++).
        forward: ATM forward (positive).
        expiry: option expiry in year fractions (positive).
        a, b, sigma, rho, m: raw SVI parameters.
    """
    k = ieee.log(max(strike, 1e-6) / forward)
    total_variance = svi_total_variance(a, b, sigma, rho, m, k)
    return ieee.sqrt(max(0.0, total_variance / expiry))


class SviSpecs:
    """The SVI model policy the C++ XABR template is instantiated with.

    # C++ parity: ``struct detail::SviSpecs`` (sviinterpolation.hpp:57-140).

    ``XABRInterpolationImpl<Model>`` is generic over a "specs" type supplying
    the parameter count, the default/initial values, the multi-start guess
    rule, the residual weights and — the substantive part — a bijection
    between the constrained SVI box and unconstrained R^5, so that an
    *unconstrained* optimiser can be used. :meth:`direct` maps R^5 into the
    box, :meth:`inverse` maps back.

    The bijection is load-bearing, not decorative: for any ``x`` in R^5,
    :meth:`direct` yields ``sigma > 0``, ``|rho| < 1``,
    ``b (1 + |rho|) < 4`` and ``a + b sigma sqrt(1 - rho^2) = eps1 + x0^2 > 0``
    — i.e. every point the C++ optimiser can visit already satisfies
    :func:`check_svi_parameters`.

    Every method is stateless; the class is instantiable to mirror the C++
    call sites (``Model().direct(...)``).
    """

    __slots__ = ()

    def dimension(self) -> int:
        """Number of model parameters (5). C++ ``dimension``."""
        return 5

    def eps1(self) -> float:
        """Lower clamp used by :meth:`direct` / :meth:`inverse`. C++ ``eps1``."""
        return 0.000001

    def eps2(self) -> float:
        """Rho / b saturation level. C++ ``eps2``."""
        return 0.999999

    def default_values(
        self,
        params: list[float],
        param_is_fixed: list[bool],
        forward: float,
        expiry_time: float,
        add_params: Sequence[float],
    ) -> None:
        """Fill any ``NULL_REAL`` slot of ``params`` in place.

        # C++ parity: ``defaultValues`` (sviinterpolation.hpp:59-80).

        Order matters and is *not* the parameter order: sigma, rho and m are
        defaulted first because ``b``'s default reads rho, and ``a``'s default
        reads b, sigma, rho and m. ``forward``, ``param_is_fixed`` and
        ``add_params`` are accepted and ignored, as in C++.
        """
        del param_is_fixed, forward, add_params
        if params[2] == NULL_REAL:
            params[2] = 0.1
        if params[3] == NULL_REAL:
            params[3] = -0.4
        if params[4] == NULL_REAL:
            params[4] = 0.0
        if params[1] == NULL_REAL:
            params[1] = 2.0 / (1.0 + abs(params[3]))
        if params[0] == NULL_REAL:
            params[0] = max(
                0.20 * 0.20 * expiry_time
                - params[1]
                * (
                    params[3] * (-params[4])
                    + ieee.sqrt((-params[4]) * (-params[4]) + params[2] * params[2])
                ),
                -params[1] * params[2] * ieee.sqrt(1.0 - params[3] * params[3]) + self.eps1(),
            )

    def guess(
        self,
        values: Array,
        param_is_fixed: Sequence[bool],
        forward: float,
        expiry_time: float,
        r: Sequence[float],
        add_params: Sequence[float],
    ) -> None:
        """Seed ``values`` in place from the low-discrepancy draws ``r``.

        # C++ parity: ``guess`` (sviinterpolation.hpp:81-97).

        ``r`` is consumed by a single running index in the order
        sigma, rho, m, b, a — *not* the parameter order — and a fixed
        parameter consumes nothing. Getting that order wrong silently
        reshuffles a multi-start search. ``b`` reads the freshly drawn rho
        and ``a`` reads the freshly drawn b/sigma/rho, so the write order is
        load-bearing too.
        """
        del forward, add_params
        j = 0
        if not param_is_fixed[2]:
            values[2] = r[j] + self.eps1()
            j += 1
        if not param_is_fixed[3]:
            values[3] = (2.0 * r[j] - 1.0) * self.eps2()
            j += 1
        if not param_is_fixed[4]:
            values[4] = 2.0 * r[j] - 1.0
            j += 1
        if not param_is_fixed[1]:
            values[1] = r[j] * 4.0 / (1.0 + abs(float(values[3]))) * self.eps2()
            j += 1
        if not param_is_fixed[0]:
            values[0] = r[j] * expiry_time - self.eps2() * (
                float(values[1])
                * float(values[2])
                * ieee.sqrt(1.0 - float(values[3]) * float(values[3]))
            )

    def inverse(
        self,
        y: Array,
        param_is_fixed: Sequence[bool],
        params: Sequence[float],
        forward: float,
    ) -> Array:
        """Constrained ``y`` -> unconstrained ``x``.

        # C++ parity: ``inverse`` (sviinterpolation.hpp:98-109).

        Inverse of :meth:`direct`. Note C++ ignores ``paramIsFixed`` here —
        the fixed slots are inverted anyway and then discarded by the
        projection, so this is *not* a left inverse of ``direct`` when
        anything is fixed. A fixed value outside the image of ``direct``
        gives NaN there, not an error.
        """
        del param_is_fixed, params, forward
        eps1 = self.eps1()
        eps2 = self.eps2()
        x = np.zeros(5, dtype=np.float64)
        y0, y1, y2, y3, y4 = (float(y[i]) for i in range(5))
        x[2] = sqrt(y2 - eps1)
        x[3] = ieee.asin(y3 / eps2) if abs(y3) <= eps2 else math.nan
        x[4] = y4
        x[1] = ieee.tan(y1 / 4.0 * (1.0 + abs(y3)) / eps2 * math.pi - math.pi / 2.0)
        x[0] = sqrt(y0 - eps1 + y1 * y2 * sqrt(1.0 - y3 * y3))
        return x

    def direct(
        self,
        x: Array,
        param_is_fixed: Sequence[bool],
        params: Sequence[float],
        forward: float,
    ) -> Array:
        """Unconstrained ``x`` -> constrained ``y``.

        # C++ parity: ``direct`` (sviinterpolation.hpp:112-129).

        The ``paramIsFixed`` arms for ``a`` and ``b`` copy ``params[k]``
        straight through and short-circuit the transform — and ``a``'s
        transform reads the *resulting* ``y[1]``, so pinning ``b`` changes
        ``a``'s value for the same ``x``.
        """
        del forward
        eps1 = self.eps1()
        eps2 = self.eps2()
        y = np.zeros(5, dtype=np.float64)
        x0, x1, x2, x3, x4 = (float(x[i]) for i in range(5))
        y[2] = x2 * x2 + eps1
        y[3] = ieee.sin(x3) * eps2
        y[4] = x4
        y[1] = (
            params[1]
            if param_is_fixed[1]
            else (math.atan(x1) + math.pi / 2.0)
            / math.pi
            * eps2
            * 4.0
            / (1.0 + abs(float(y[3])))
        )
        y[0] = (
            params[0]
            if param_is_fixed[0]
            else eps1
            + x0 * x0
            - float(y[1]) * float(y[2]) * ieee.sqrt(1.0 - float(y[3]) * float(y[3]))
        )
        return y

    def weight(
        self,
        strike: float,
        forward: float,
        std_dev: float,
        add_params: Sequence[float],
    ) -> float:
        """Per-strike residual weight — the Black vega wrt std dev.

        # C++ parity: ``weight`` (sviinterpolation.hpp:130-133). Unlike
        # ``SABRSpecs::weight`` this passes no displacement, so ``addParams``
        # is unused; SVI has no shift.
        """
        del add_params
        return black_formula_std_dev_derivative(strike, forward, std_dev, 1.0)

    def instance(
        self,
        t: float,
        forward: float,
        params: Sequence[float],
        add_params: Sequence[float],
    ) -> SviSmileSection:
        """Build the bound model.

        # C++ parity: ``instance`` / ``typedef SviWrapper type``
        # (sviinterpolation.hpp:55, 134-139) where
        # ``typedef SviSmileSection SviWrapper``.
        """
        del add_params
        from pquantlib.experimental.volatility.svi_smile_section import (  # noqa: PLC0415
            SviSmileSection,
        )

        a, b, sigma, rho, m = (float(v) for v in params)
        return SviSmileSection(
            forward=forward, svi_params=(a, b, sigma, rho, m), exercise_time=t
        )


class SviInterpolation(XabrInterpolation):
    """Fit raw-SVI ``(a, b, sigma, rho, m)`` to a strike-vol slice.

    # C++ parity: ``SviInterpolation`` (sviinterpolation.hpp:144-188).

    Args:
        strikes / volatilities: the slice, strikes ascending.
        t: option expiry in year fractions (positive).
        forward: ATM forward.
        a, b, sigma, rho, m: start values; ``None`` or :data:`NULL_REAL`
            asks for the :meth:`SviSpecs.default_values` rule, and such a
            parameter is free even if its ``*_is_fixed`` flag is set.
        a_is_fixed .. m_is_fixed: pin a parameter at its start value.
        vega_weighted .. max_guesses: see :class:`XabrInterpolation`.
    """

    def __init__(
        self,
        strikes: Sequence[float],
        volatilities: Sequence[float],
        t: float,
        forward: float,
        a: float | None = None,
        b: float | None = None,
        sigma: float | None = None,
        rho: float | None = None,
        m: float | None = None,
        a_is_fixed: bool = False,
        b_is_fixed: bool = False,
        sigma_is_fixed: bool = False,
        rho_is_fixed: bool = False,
        m_is_fixed: bool = False,
        vega_weighted: bool = True,
        end_criteria: EndCriteria | None = None,
        optimization_method: OptimizationMethod | None = None,
        error_accept: float = 0.0020,
        use_max_error: bool = False,
        max_guesses: int = 50,
    ) -> None:
        super().__init__(
            SviSpecs(),
            strikes,
            volatilities,
            t,
            forward,
            [as_null(a), as_null(b), as_null(sigma), as_null(rho), as_null(m)],
            [a_is_fixed, b_is_fixed, sigma_is_fixed, rho_is_fixed, m_is_fixed],
            vega_weighted,
            end_criteria,
            optimization_method,
            error_accept,
            use_max_error,
            max_guesses,
        )

    def a(self) -> float:
        return self._params[0]

    def b(self) -> float:
        return self._params[1]

    def sigma(self) -> float:
        return self._params[2]

    def rho(self) -> float:
        return self._params[3]

    def m(self) -> float:
        return self._params[4]


class Svi:
    """Svi interpolation factory and traits.

    # C++ parity: ``class Svi`` (sviinterpolation.hpp:191-238).

    Holds the fit configuration and stamps out a :class:`SviInterpolation`
    per strike/vol slice, so a caller can configure the smile model once and
    hand the factory to something that interpolates many slices. ``global_``
    is the C++ ``static const bool global`` traits flag telling the
    interpolated-curve machinery this interpolation is fitted over all points
    at once rather than piecewise.

    Note the C++ default for ``vega_weighted`` differs between ``Svi``
    (``false``) and ``SviInterpolation`` (``true``); the factory default is
    reproduced here.

    Args:
        t: option expiry in year fractions.
        forward: ATM forward.
        a, b, sigma, rho, m: SVI initial values. Pass :data:`NULL_REAL` (or
            ``None``) for "use the :meth:`SviSpecs.default_values` rule",
            which is what the C++ ``Null<Real>()`` sentinel means.
        a_is_fixed .. m_is_fixed: pin a parameter during the fit.
        vega_weighted .. max_guesses: see :class:`XabrInterpolation`.
    """

    #: C++ ``static const bool global = true``.
    global_: Final[bool] = True

    def __init__(
        self,
        t: float,
        forward: float,
        a: float | None,
        b: float | None,
        sigma: float | None,
        rho: float | None,
        m: float | None,
        a_is_fixed: bool,
        b_is_fixed: bool,
        sigma_is_fixed: bool,
        rho_is_fixed: bool,
        m_is_fixed: bool,
        vega_weighted: bool = False,
        end_criteria: EndCriteria | None = None,
        optimization_method: OptimizationMethod | None = None,
        error_accept: float = 0.0020,
        use_max_error: bool = False,
        max_guesses: int = 50,
    ) -> None:
        self._t: float = t
        self._forward: float = forward
        self._a: float | None = a
        self._b: float | None = b
        self._sigma: float | None = sigma
        self._rho: float | None = rho
        self._m: float | None = m
        self._a_is_fixed: bool = a_is_fixed
        self._b_is_fixed: bool = b_is_fixed
        self._sigma_is_fixed: bool = sigma_is_fixed
        self._rho_is_fixed: bool = rho_is_fixed
        self._m_is_fixed: bool = m_is_fixed
        self._vega_weighted: bool = vega_weighted
        self._end_criteria: EndCriteria | None = end_criteria
        self._optimization_method: OptimizationMethod | None = optimization_method
        self._error_accept: float = error_accept
        self._use_max_error: bool = use_max_error
        self._max_guesses: int = max_guesses

    def interpolate(
        self, strikes: Sequence[float], volatilities: Sequence[float]
    ) -> SviInterpolation:
        """Fit a :class:`SviInterpolation` to one strike/vol slice.

        # C++ parity: ``Svi::interpolate`` (sviinterpolation.hpp:216-224).
        """
        return SviInterpolation(
            strikes,
            volatilities,
            self._t,
            self._forward,
            a=self._a,
            b=self._b,
            sigma=self._sigma,
            rho=self._rho,
            m=self._m,
            a_is_fixed=self._a_is_fixed,
            b_is_fixed=self._b_is_fixed,
            sigma_is_fixed=self._sigma_is_fixed,
            rho_is_fixed=self._rho_is_fixed,
            m_is_fixed=self._m_is_fixed,
            vega_weighted=self._vega_weighted,
            end_criteria=self._end_criteria,
            optimization_method=self._optimization_method,
            error_accept=self._error_accept,
            use_max_error=self._use_max_error,
            max_guesses=self._max_guesses,
        )


__all__ = [
    "Svi",
    "SviInterpolation",
    "SviSpecs",
    "check_svi_parameters",
    "svi_total_variance",
    "svi_volatility",
]
