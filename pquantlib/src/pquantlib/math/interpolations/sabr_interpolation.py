"""SABRInterpolation — fits SABR (alpha, beta, nu, rho) to a strike-vol slice.

# C++ parity: ql/math/interpolations/sabrinterpolation.hpp (v1.43).

:class:`SABRSpecs` is the model policy, :class:`SABRInterpolation` the
calibration (:class:`~pquantlib.math.interpolations.xabr_interpolation.XabrInterpolation`)
with that policy, and :class:`SABR` the factory.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array, dot_product
from pquantlib.math.ieee import log, power, sqrt
from pquantlib.math.interpolations.sabr_formula import (
    shifted_sabr_smile,
    shifted_sabr_volatility,
    validate_sabr_parameters,
)
from pquantlib.math.interpolations.xabr_interpolation import XabrInterpolation
from pquantlib.math.optimization.end_criteria import NULL_REAL, EndCriteria
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.pricingengines.black_formula import black_formula_std_dev_derivative
from pquantlib.termstructures.volatility.volatility_type import VolatilityType


def as_null(value: float | None) -> float:
    """Map the Pythonic ``None`` onto the C++ ``Null<Real>()`` sentinel.

    # C++ parity: none — bridges Python's ``None`` onto the sentinel the XABR
    # ``*Specs`` classes test against (ql/utilities/null.hpp).
    """
    return NULL_REAL if value is None else float(value)


def xabr_interpolation_error(
    residuals: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> float:
    """RMS-like fit error every XABR interpolation reports.

    # C++ parity: ``XABRInterpolationImpl::interpolationError``
    # (xabrinterpolation.hpp:246-251 @ v1.43)::
    #
    #     squaredError = sum_i w_i * e_i^2
    #     error        = sqrt(n * squaredError / (n == 1 ? 1 : n - 1))
    #
    # Note the ``n - 1`` denominator: this is NOT ``sqrt(mean(e^2))``. With
    # the default flat weights ``w_i = 1/n`` it collapses to
    # ``sqrt(sum(e^2) / (n - 1))``, which is larger than the plain RMS by
    # ``sqrt(n / (n - 1))``.
    """
    n = residuals.size
    if n == 0:
        return 0.0
    squared_error = dot_product(residuals * residuals, weights)
    return ieee.sqrt(n * squared_error / (1 if n == 1 else n - 1))


class SABRWrapper:
    """Bind (t, forward, params, shift) and evaluate the SABR smile.

    # C++ parity: ``class detail::SABRWrapper`` (sabrinterpolation.hpp:41-62).

    The model instance the XABR machinery holds while calibrating: it
    validates its inputs once at construction and then answers
    ``volatility(strike, volatility_type)`` from the closed form.

    Args:
        t: option expiry, in year fractions.
        forward: the ATM forward.
        params: ``[alpha, beta, nu, rho]``.
        add_params: model extras; ``add_params[0]`` is the shift when
            present, otherwise the shift is 0.
    """

    __slots__ = ("_forward", "_params", "_shift", "_t")

    def __init__(
        self,
        t: float,
        forward: float,
        params: Sequence[float],
        add_params: Sequence[float] = (),
    ) -> None:
        self._t: float = t
        self._forward: float = forward
        # Not a copy: C++ keeps a reference, so the model of the last start answers
        # with the best parameters once the calibration has stored them.
        self._params: Sequence[float] = params
        self._shift: float = 0.0 if len(add_params) == 0 else float(add_params[0])
        if not self._forward + self._shift > 0.0:
            qassert.fail(
                f"forward+shift must be positive: {self._forward:g} with shift {self._shift:g} not allowed"
            )
        validate_sabr_parameters(
            self._params[0], self._params[1], self._params[2], self._params[3]
        )

    def volatility(
        self, x: float, volatility_type: VolatilityType = VolatilityType.ShiftedLognormal
    ) -> float:
        """SABR volatility at strike ``x``.

        # C++ parity: sabrinterpolation.hpp:53-56.
        """
        return shifted_sabr_volatility(
            x,
            self._forward,
            self._t,
            self._params[0],
            self._params[1],
            self._params[2],
            self._params[3],
            self._shift,
            volatility_type,
        )

    def volatilities(
        self, strikes: Sequence[float], volatility_type: VolatilityType = VolatilityType.ShiftedLognormal
    ) -> list[float]:
        """:meth:`volatility` at every strike."""
        alpha, beta, nu, rho = self._params
        return shifted_sabr_smile(
            strikes, self._forward, self._t, alpha, beta, nu, rho, self._shift, volatility_type
        )


class SABRSpecs:
    """The SABR model policy the C++ XABR template is instantiated with.

    # C++ parity: ``struct detail::SABRSpecs`` (sabrinterpolation.hpp:64-142).

    ``XABRInterpolation<Model>`` is generic over a "specs" type supplying the
    parameter count, the default/initial values, the residual weights and —
    the substantive part — a bijection between the constrained parameter box
    and unconstrained R^4, so that an *unconstrained* optimiser can be used.
    :meth:`direct` maps R^4 into the box, :meth:`inverse` maps back.

    Every method is stateless; the class is instantiable to mirror the C++
    call sites (``Model().direct(...)``).
    """

    __slots__ = ()

    def dimension(self) -> int:
        """Number of model parameters (4). C++ ``dimension``."""
        return 4

    def eps1(self) -> float:
        """Lower clamp used by :meth:`direct` / :meth:`inverse`. C++ ``eps1``."""
        return 0.0000001

    def eps2(self) -> float:
        """Rho saturation level. C++ ``eps2``."""
        return 0.9999

    def dilation_factor(self) -> float:
        """Unused in the live formulas; kept for parity. C++ ``dilationFactor``."""
        return 0.001

    def default_values(
        self,
        params: list[float],
        param_is_fixed: list[bool],
        forward: float,
        expiry_time: float,
        add_params: Sequence[float],
    ) -> None:
        """Fill any ``NULL_REAL`` slot of ``params`` in place.

        # C++ parity: ``defaultValues`` (sabrinterpolation.hpp:66-81).

        Order matters: beta is defaulted first because alpha's default reads
        it. ``expiry_time`` and ``param_is_fixed`` are accepted and ignored,
        as in C++.
        """
        del param_is_fixed, expiry_time
        shift = 0.0 if len(add_params) == 0 else float(add_params[0])
        if params[1] == NULL_REAL:
            params[1] = 0.5
        if params[0] == NULL_REAL:
            # adapt alpha to beta level
            params[0] = 0.2 * (
                power(forward + shift, 1.0 - params[1]) if params[1] < 0.9999 else 1.0
            )
        if params[2] == NULL_REAL:
            params[2] = ieee.sqrt(0.4)
        if params[3] == NULL_REAL:
            params[3] = 0.0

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

        # C++ parity: ``guess`` (sabrinterpolation.hpp:82-99).

        ``r`` is consumed by a single running index in the order
        beta, alpha, nu, rho — *not* the parameter order — and a fixed
        parameter consumes nothing. Getting that order wrong silently
        reshuffles a multi-start search.
        """
        del expiry_time
        shift = 0.0 if len(add_params) == 0 else float(add_params[0])
        j = 0
        if not param_is_fixed[1]:
            values[1] = (1.0 - 2e-6) * r[j] + 1e-6
            j += 1
        if not param_is_fixed[0]:
            values[0] = (1.0 - 2e-6) * r[j] + 1e-6  # lognormal vol guess
            j += 1
            # adapt this to beta level
            if values[1] < 0.999:
                values[0] *= ieee.power(forward + shift, 1.0 - float(values[1]))
        if not param_is_fixed[2]:
            values[2] = 1.5 * r[j] + 1e-6
            j += 1
        if not param_is_fixed[3]:
            values[3] = (2.0 * r[j] - 1.0) * (1.0 - 1e-6)

    def inverse(
        self,
        y: Array,
        param_is_fixed: Sequence[bool],
        params: Sequence[float],
        forward: float,
    ) -> Array:
        """Constrained ``y`` -> unconstrained ``x``.

        # C++ parity: ``inverse`` (sabrinterpolation.hpp:103-114).

        Inverse of :meth:`direct`. The alpha/nu branches switch to a linear
        arm above ``25 + eps1`` so the map stays well conditioned far out;
        beta goes through ``sqrt(-log(.))`` and rho through ``asin(./eps2)``.
        """
        del param_is_fixed, params, forward
        eps1 = self.eps1()
        x = np.zeros(4, dtype=np.float64)
        y0 = float(y[0])
        x[0] = sqrt(y0 - eps1) if y0 < 25.0 + eps1 else (y0 - eps1 + 25.0) / 10.0
        # C++ keeps the commented-out arctan alternative for beta; the live
        # branch is the sqrt(-log(.)) one.
        x[1] = sqrt(-log(float(y[1])))
        y2 = float(y[2])
        x[2] = sqrt(y2 - eps1) if y2 < 25.0 + eps1 else (y2 - eps1 + 25.0) / 10.0
        y3 = float(y[3]) / self.eps2()
        x[3] = ieee.asin(y3) if abs(y3) <= 1.0 else math.nan
        return x

    def direct(
        self,
        x: Array,
        param_is_fixed: Sequence[bool],
        params: Sequence[float],
        forward: float,
    ) -> Array:
        """Unconstrained ``x`` -> constrained ``y``.

        # C++ parity: ``direct`` (sabrinterpolation.hpp:115-130).

        Note the saturating arms: beyond ``|x| = 5`` alpha and nu grow
        linearly rather than quadratically, beta collapses to ``eps1`` once
        ``|x1|`` reaches ``sqrt(-log(eps1))``, and rho saturates at
        ``+/- eps2`` beyond ``|x3| = 2.5 pi``. Those are the branches a port
        is tempted to drop as unreachable; the optimiser does reach them.
        """
        del param_is_fixed, params, forward
        eps1 = self.eps1()
        eps2 = self.eps2()
        x0, x1, x2, x3 = x.tolist()
        return np.array(
            [
                x0 * x0 + eps1 if abs(x0) < 5.0 else (10.0 * abs(x0) - 25.0) + eps1,
                ieee.exp(-(x1 * x1)) if abs(x1) < ieee.sqrt(-ieee.log(eps1)) else eps1,
                x2 * x2 + eps1 if abs(x2) < 5.0 else (10.0 * abs(x2) - 25.0) + eps1,
                eps2 * ieee.sin(x3) if abs(x3) < 2.5 * math.pi else eps2 * (1.0 if x3 > 0.0 else -1.0),
            ]
        )

    def weight(
        self,
        strike: float,
        forward: float,
        std_dev: float,
        add_params: Sequence[float],
    ) -> float:
        """Per-strike residual weight — the Black vega wrt std dev.

        # C++ parity: ``weight`` (sabrinterpolation.hpp:131-135). Note C++
        # indexes ``addParams[0]`` unconditionally here, so a caller that
        # reaches ``weight`` must supply the shift.
        """
        return black_formula_std_dev_derivative(
            strike, forward, std_dev, 1.0, float(add_params[0])
        )

    def instance(
        self,
        t: float,
        forward: float,
        params: Sequence[float],
        add_params: Sequence[float],
    ) -> SABRWrapper:
        """Build the bound model. C++ ``instance`` / ``typedef SABRWrapper type``."""
        return SABRWrapper(t, forward, params, add_params)


class SABRInterpolation(XabrInterpolation):
    """Fit SABR ``(alpha, beta, nu, rho)`` to a strike-vol slice.

    # C++ parity: ``SABRInterpolation`` (sabrinterpolation.hpp:150-194).

    Args:
        strikes / volatilities: the slice, strikes ascending.
        t: option expiry in year fractions (positive).
        forward: ATM forward.
        alpha, beta, nu, rho: start values; ``None`` or :data:`NULL_REAL`
            asks for the :meth:`SABRSpecs.default_values` rule, and such a
            parameter is free even if its ``*_is_fixed`` flag is set.
        alpha_is_fixed .. rho_is_fixed: pin a parameter at its start value.
        vega_weighted .. max_guesses: see :class:`XabrInterpolation`.
        shift: shift of the strikes and of the forward.
        volatility_type: what the volatilities are.
    """

    def __init__(
        self,
        strikes: Sequence[float],
        volatilities: Sequence[float],
        t: float,
        forward: float,
        alpha: float | None = None,
        beta: float | None = None,
        nu: float | None = None,
        rho: float | None = None,
        alpha_is_fixed: bool = False,
        beta_is_fixed: bool = False,
        nu_is_fixed: bool = False,
        rho_is_fixed: bool = False,
        vega_weighted: bool = True,
        end_criteria: EndCriteria | None = None,
        optimization_method: OptimizationMethod | None = None,
        error_accept: float = 0.0020,
        use_max_error: bool = False,
        max_guesses: int = 50,
        shift: float = 0.0,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
    ) -> None:
        # The base class calibrates in its constructor.
        self._volatility_type: VolatilityType = volatility_type
        super().__init__(
            SABRSpecs(),
            strikes,
            volatilities,
            t,
            forward,
            [as_null(alpha), as_null(beta), as_null(nu), as_null(rho)],
            [alpha_is_fixed, beta_is_fixed, nu_is_fixed, rho_is_fixed],
            vega_weighted,
            end_criteria,
            optimization_method,
            error_accept,
            use_max_error,
            max_guesses,
            [shift],
        )

    def _value(self, x: float) -> float:
        assert isinstance(self._model, SABRWrapper)
        return self._model.volatility(x, self._volatility_type)

    def _volatilities(self, strikes: list[float]) -> list[float]:
        assert isinstance(self._model, SABRWrapper)
        return self._model.volatilities(strikes, self._volatility_type)

    def alpha(self) -> float:
        return self._params[0]

    def beta(self) -> float:
        return self._params[1]

    def nu(self) -> float:
        return self._params[2]

    def rho(self) -> float:
        return self._params[3]


# The class carries the C++ spelling, ``SABRInterpolation``. PQuantLib
# originally landed it as ``SabrInterpolation`` and a good deal of the library
# imports that name, so it stays as the alias.
SabrInterpolation = SABRInterpolation


class SABR:
    """SABR interpolation factory and traits.

    # C++ parity: ``class SABR`` (sabrinterpolation.hpp:198-245).

    Holds the fit configuration and stamps out a
    :class:`SabrInterpolation` per strike/vol slice, so a caller can
    configure the smile model once and hand the factory to something that
    interpolates many slices. ``global`` is the C++ static traits flag that
    tells the interpolated-curve machinery this interpolation is fitted over
    all points at once rather than piecewise.

    Note the C++ default for ``vega_weighted`` differs between ``SABR``
    (``false``) and ``SABRInterpolation`` (``true``); the factory default is
    reproduced here.
    """

    #: C++ ``static const bool global = true``.
    global_: Final[bool] = True

    def __init__(
        self,
        t: float,
        forward: float,
        alpha: float | None,
        beta: float | None,
        nu: float | None,
        rho: float | None,
        alpha_is_fixed: bool,
        beta_is_fixed: bool,
        nu_is_fixed: bool,
        rho_is_fixed: bool,
        vega_weighted: bool = False,
        end_criteria: EndCriteria | None = None,
        optimization_method: OptimizationMethod | None = None,
        error_accept: float = 0.0020,
        use_max_error: bool = False,
        max_guesses: int = 50,
        shift: float = 0.0,
    ) -> None:
        self._t: float = t
        self._forward: float = forward
        self._alpha: float | None = alpha
        self._beta: float | None = beta
        self._nu: float | None = nu
        self._rho: float | None = rho
        self._alpha_is_fixed: bool = alpha_is_fixed
        self._beta_is_fixed: bool = beta_is_fixed
        self._nu_is_fixed: bool = nu_is_fixed
        self._rho_is_fixed: bool = rho_is_fixed
        self._vega_weighted: bool = vega_weighted
        self._end_criteria: EndCriteria | None = end_criteria
        self._optimization_method: OptimizationMethod | None = optimization_method
        self._error_accept: float = error_accept
        self._use_max_error: bool = use_max_error
        self._max_guesses: int = max_guesses
        self._shift: float = shift

    def interpolate(
        self, strikes: Sequence[float], volatilities: Sequence[float]
    ) -> SabrInterpolation:
        """Fit a :class:`SabrInterpolation` to one strike/vol slice.

        # C++ parity: ``SABR::interpolate`` (sabrinterpolation.hpp:222-230).
        """
        return SabrInterpolation(
            strikes,
            volatilities,
            self._t,
            self._forward,
            alpha=self._alpha,
            beta=self._beta,
            nu=self._nu,
            rho=self._rho,
            alpha_is_fixed=self._alpha_is_fixed,
            beta_is_fixed=self._beta_is_fixed,
            nu_is_fixed=self._nu_is_fixed,
            rho_is_fixed=self._rho_is_fixed,
            vega_weighted=self._vega_weighted,
            end_criteria=self._end_criteria,
            optimization_method=self._optimization_method,
            error_accept=self._error_accept,
            use_max_error=self._use_max_error,
            max_guesses=self._max_guesses,
            shift=self._shift,
        )


__all__ = [
    "NULL_REAL",
    "SABR",
    "SABRInterpolation",
    "SABRSpecs",
    "SABRWrapper",
    "SabrInterpolation",
    "as_null",
    "xabr_interpolation_error",
]
