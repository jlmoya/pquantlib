"""NoArbSabrInterpolation — fit no-arbitrage SABR to a strike-vol slice.

# C++ parity: ql/experimental/volatility/noarbsabrinterpolation.hpp (v1.43).

:class:`NoArbSabrSpecs` is the model policy, :class:`NoArbSabrInterpolation`
the calibration of :class:`XabrInterpolation` with that policy, and
:class:`NoArbSabr` the interpolation factory/traits class.

The admissible region is not that of plain SABR: the model bounds
``sigmaI = alpha * forward^(beta-1)`` rather than ``alpha`` itself, and
``beta``, ``nu`` and ``rho`` have the bounds of ``detail::NoArbSabrModel``.
Every model evaluation integrates the terminal density, so a fit costs
much more than one of plain SABR.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

import numpy as np

from pquantlib import qassert
from pquantlib.experimental.volatility.no_arb_sabr import (
    BETA_MAX,
    BETA_MIN,
    NU_MAX,
    NU_MIN,
    RHO_MAX,
    RHO_MIN,
    SIGMA_I_MAX,
    SIGMA_I_MIN,
)
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.interpolations.sabr_interpolation import SABRSpecs, as_null
from pquantlib.math.interpolations.xabr_interpolation import XabrInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.pricingengines.black_formula import black_formula_std_dev_derivative

if TYPE_CHECKING:  # pragma: no cover - import cycle broken at runtime
    from pquantlib.experimental.volatility.no_arb_sabr_smile_section import (
        NoArbSabrSmileSection,
    )


class NoArbSabrSpecs:
    """The no-arb-SABR model policy the C++ XABR template is instantiated with.

    # C++ parity: ``struct detail::NoArbSabrSpecs``
    # (noarbsabrinterpolation.hpp:38-190).

    Same role as :class:`SABRSpecs` — parameter count, defaults, multi-start
    guess rule, residual weights and the constrained<->unconstrained
    bijection — but the box is the Doust admissible region, and the alpha
    axis is parameterised through ``sigmaI = alpha * forward^(beta - 1)``
    rather than through alpha directly. That coupling is why
    :meth:`direct` and :meth:`default_values` have to adjust *beta* when
    alpha is pinned outside the sigmaI band.

    Every method is stateless; the class is instantiable to mirror the C++
    call sites (``Model().direct(...)``).
    """

    __slots__ = ()

    def dimension(self) -> int:
        """Number of model parameters (4). C++ ``dimension``."""
        return 4

    def eps(self) -> float:
        """Relative nudge used when snapping sigmaI into its band. C++ ``eps``."""
        return 0.000001

    def default_values(
        self,
        params: list[float],
        param_is_fixed: list[bool],
        forward: float,
        expiry_time: float,
        add_params: Sequence[float],
    ) -> None:
        """Fill any ``NULL_REAL`` slot of ``params`` in place, then snap sigmaI.

        # C++ parity: ``defaultValues`` (noarbsabrinterpolation.hpp:41-73).

        Runs :meth:`SABRSpecs.default_values` first, then checks
        ``sigmaI = alpha * F^(beta - 1)`` against the Doust band and repairs
        it: by rescaling alpha when alpha is free, otherwise by rescaling
        beta when beta is free, otherwise not at all (the model constructor
        raises later — C++ says so in a comment and does the same).

        # C++ parity note: ``sigmaI`` is computed ONCE, before both branches,
        # so the ``> sigmaI_max`` test still sees the pre-repair value. It
        # cannot be both below the floor and above the cap, so the ordering
        # is unobservable — but it is reproduced verbatim.
        #
        # C++ parity note: the beta repair is ``1 + log(bound/alpha)/log(F)``
        # with NO clamp to [beta_min, beta_max]; for a small forward it
        # readily returns a beta outside the admissible range (e.g. -0.1156
        # for alpha=0.001, F=0.03). Reproduced as-is.
        """
        SABRSpecs().default_values(params, param_is_fixed, forward, expiry_time, add_params)
        eps = self.eps()
        sigma_i = params[0] * ieee.power(forward, params[1] - 1.0)
        if sigma_i < SIGMA_I_MIN:
            if not param_is_fixed[0]:
                params[0] = SIGMA_I_MIN * (1.0 + eps) / ieee.power(forward, params[1] - 1.0)
            elif not param_is_fixed[1]:
                params[1] = 1.0 + ieee.log(SIGMA_I_MIN * (1.0 + eps) / params[0]) / ieee.log(
                    forward
                )
        if sigma_i > SIGMA_I_MAX:
            if not param_is_fixed[0]:
                params[0] = SIGMA_I_MAX * (1.0 - eps) / ieee.power(forward, params[1] - 1.0)
            elif not param_is_fixed[1]:
                params[1] = 1.0 + ieee.log(SIGMA_I_MAX * (1.0 - eps) / params[0]) / ieee.log(
                    forward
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

        # C++ parity: ``guess`` (noarbsabrinterpolation.hpp:74-102).

        ``r`` is consumed by a single running index in the order
        beta, alpha, nu, rho — *not* the parameter order — and a fixed
        parameter consumes nothing. The alpha draw is made in sigmaI space,
        squeezed by ``(1 - eps)`` and offset by ``eps/2`` to stay strictly
        inside the band, then divided by ``F^(beta - 1)`` using the beta
        that was *just* written.
        """
        del expiry_time, add_params
        eps = self.eps()
        j = 0
        if not param_is_fixed[1]:
            values[1] = BETA_MIN + (BETA_MAX - BETA_MIN) * r[j]
            j += 1
        if not param_is_fixed[0]:
            sigma_i = SIGMA_I_MIN + (SIGMA_I_MAX - SIGMA_I_MIN) * r[j]
            j += 1
            sigma_i *= 1.0 - eps
            sigma_i += eps / 2.0
            values[0] = sigma_i / ieee.power(forward, float(values[1]) - 1.0)
        if not param_is_fixed[2]:
            values[2] = NU_MIN + (NU_MAX - NU_MIN) * r[j]
            j += 1
        if not param_is_fixed[3]:
            values[3] = RHO_MIN + (RHO_MAX - RHO_MIN) * r[j]

    def inverse(
        self,
        y: Array,
        param_is_fixed: Sequence[bool],
        params: Sequence[float],
        forward: float,
    ) -> Array:
        """Constrained ``y`` -> unconstrained ``x``.

        # C++ parity: ``inverse`` (noarbsabrinterpolation.hpp:103-128).

        Each axis is the ``tan`` inverse of the ``atan`` map in
        :meth:`direct`. Note the alpha axis inverts ``sigmaI``, not alpha.

        # C++ parity note: the alpha branch writes ``- M_PI/2`` where beta,
        # nu and rho write ``+ M_PI/2``. The two spellings produce the same
        # number because ``tan`` has period pi, so the asymmetry is cosmetic;
        # it is reproduced verbatim rather than normalised.
        """
        del param_is_fixed, params
        x = np.zeros(4, dtype=np.float64)
        y0, y1, y2, y3 = (float(y[i]) for i in range(4))
        half_pi = math.pi / 2.0
        x[1] = ieee.tan((y1 - BETA_MIN) / (BETA_MAX - BETA_MIN) * math.pi + half_pi)
        x[0] = ieee.tan(
            (y0 * ieee.power(forward, y1 - 1.0) - SIGMA_I_MIN)
            / (SIGMA_I_MAX - SIGMA_I_MIN)
            * math.pi
            - half_pi
        )
        x[2] = ieee.tan((y2 - NU_MIN) / (NU_MAX - NU_MIN) * math.pi + half_pi)
        x[3] = ieee.tan((y3 - RHO_MIN) / (RHO_MAX - RHO_MIN) * math.pi + half_pi)
        return x

    def direct(
        self,
        x: Array,
        param_is_fixed: Sequence[bool],
        params: Sequence[float],
        forward: float,
    ) -> Array:
        """Unconstrained ``x`` -> constrained ``y``.

        # C++ parity: ``direct`` (noarbsabrinterpolation.hpp:129-179).

        Order is load-bearing: beta is resolved first because the alpha axis
        divides by ``F^(beta - 1)``. When alpha is pinned, beta is then
        *overwritten* by the log-ratio repair if the implied sigmaI leaves
        the band — discarding whatever beta the transform just produced.

        # C++ parity note: the repair is unclamped, exactly as in
        # :meth:`default_values`, and can return a beta outside
        # ``[beta_min, beta_max]``.
        """
        eps = self.eps()
        half_pi = math.pi / 2.0
        y = np.zeros(4, dtype=np.float64)
        x0, x1, x2, x3 = (float(x[i]) for i in range(4))
        if param_is_fixed[1]:
            y[1] = params[1]
        else:
            y[1] = BETA_MIN + (BETA_MAX - BETA_MIN) * (math.atan(x1) + half_pi) / math.pi
        # alpha is carried through sigmaI; if alpha is pinned we have to
        # check beta is admissible and adjust if need be.
        if param_is_fixed[0]:
            y[0] = params[0]
            sigma_i = float(y[0]) * ieee.power(forward, float(y[1]) - 1.0)
            if sigma_i < SIGMA_I_MIN:
                y[1] = 1.0 + ieee.log(SIGMA_I_MIN * (1.0 + eps) / float(y[0])) / ieee.log(forward)
            if sigma_i > SIGMA_I_MAX:
                y[1] = 1.0 + ieee.log(SIGMA_I_MAX * (1.0 - eps) / float(y[0])) / ieee.log(forward)
        else:
            sigma_i = (
                SIGMA_I_MIN
                + (SIGMA_I_MAX - SIGMA_I_MIN) * (math.atan(x0) + half_pi) / math.pi
            )
            y[0] = sigma_i / ieee.power(forward, float(y[1]) - 1.0)
        if param_is_fixed[2]:
            y[2] = params[2]
        else:
            y[2] = NU_MIN + (NU_MAX - NU_MIN) * (math.atan(x2) + half_pi) / math.pi
        if param_is_fixed[3]:
            y[3] = params[3]
        else:
            y[3] = RHO_MIN + (RHO_MAX - RHO_MIN) * (math.atan(x3) + half_pi) / math.pi
        return y

    def weight(
        self,
        strike: float,
        forward: float,
        std_dev: float,
        add_params: Sequence[float],
    ) -> float:
        """Per-strike residual weight — the Black vega wrt std dev.

        # C++ parity: ``weight`` (noarbsabrinterpolation.hpp:180-183). As in
        # ``SviSpecs::weight`` no displacement is passed; no-arb SABR has no
        # shift (a non-zero shift is rejected by the interpolation ctor).
        """
        del add_params
        return black_formula_std_dev_derivative(strike, forward, std_dev, 1.0)

    def instance(
        self,
        t: float,
        forward: float,
        params: Sequence[float],
        add_params: Sequence[float],
    ) -> NoArbSabrSmileSection:
        """Build the bound model.

        # C++ parity: ``instance`` / ``typedef NoArbSabrWrapper type``
        # (noarbsabrinterpolation.hpp:36, 184-189) where
        # ``typedef NoArbSabrSmileSection NoArbSabrWrapper``.
        """
        del add_params
        from pquantlib.experimental.volatility.no_arb_sabr_smile_section import (  # noqa: PLC0415
            NoArbSabrSmileSection,
        )

        alpha, beta, nu, rho = (float(v) for v in params)
        return NoArbSabrSmileSection(
            forward=forward, sabr_params=(alpha, beta, nu, rho), exercise_time=t
        )


class NoArbSabrInterpolation(XabrInterpolation):
    """Fit no-arbitrage SABR ``(alpha, beta, nu, rho)`` to a strike-vol slice.

    # C++ parity: ``NoArbSabrInterpolation`` (noarbsabrinterpolation.hpp:193-238).

    Args:
        strikes / volatilities: the slice, strikes ascending.
        t: option expiry in year fractions (positive).
        forward: ATM forward (positive).
        alpha, beta, nu, rho: start values; ``None`` or :data:`NULL_REAL`
            asks for the :meth:`NoArbSabrSpecs.default_values` rule, and such
            a parameter is free even if its ``*_is_fixed`` flag is set.
        alpha_is_fixed .. rho_is_fixed: pin a parameter at its start value.
        vega_weighted .. max_guesses: see :class:`XabrInterpolation`.
        shift: has to be zero.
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
    ) -> None:
        qassert.require(
            shift == 0.0, "NoArbSabrInterpolation for non zero shift not implemented"
        )
        super().__init__(
            NoArbSabrSpecs(),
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
        )

    def alpha(self) -> float:
        return self._params[0]

    def beta(self) -> float:
        return self._params[1]

    def nu(self) -> float:
        return self._params[2]

    def rho(self) -> float:
        return self._params[3]


class NoArbSabr:
    """No-arbitrage SABR interpolation factory and traits.

    # C++ parity: ``class NoArbSabr`` (noarbsabrinterpolation.hpp:241-285).

    Holds the fit configuration and stamps out a
    :class:`NoArbSabrInterpolation` per strike/vol slice. ``global_`` is the
    C++ ``static const bool global`` traits flag telling the
    interpolated-curve machinery this interpolation is fitted over all points
    at once rather than piecewise.

    Not to be confused with :class:`NoArbSabrModel` (``noarbsabr.hpp``),
    which is the Doust terminal-density model this interpolation calibrates;
    the C++ names really are ``NoArbSabr`` (factory) and ``NoArbSabrModel``
    (numerics).

    Note the C++ default for ``vega_weighted`` differs between ``NoArbSabr``
    (``false``) and ``NoArbSabrInterpolation`` (``true``); the factory
    default is reproduced here.

    Args:
        t: option expiry in year fractions.
        forward: ATM forward.
        alpha, beta, nu, rho: initial values. Pass :data:`NULL_REAL` (or
            ``None``) for "use the :meth:`NoArbSabrSpecs.default_values`
            rule", which is what the C++ ``Null<Real>()`` sentinel means.
        alpha_is_fixed .. rho_is_fixed: pin a parameter during the fit.
        vega_weighted .. max_guesses: see :class:`XabrInterpolation`.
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

    def interpolate(
        self, strikes: Sequence[float], volatilities: Sequence[float]
    ) -> NoArbSabrInterpolation:
        """Fit a :class:`NoArbSabrInterpolation` to one strike/vol slice.

        # C++ parity: ``NoArbSabr::interpolate``
        # (noarbsabrinterpolation.hpp:264-271).
        """
        return NoArbSabrInterpolation(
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
        )


__all__ = ["NoArbSabr", "NoArbSabrInterpolation", "NoArbSabrSpecs"]
