"""ZabrInterpolatedSmileSection — a smile section calibrated to one expiry.

# C++ parity: ql/termstructures/volatility/zabrinterpolatedsmilesection.hpp (v1.43).

Divergences from C++:

* C++ has a constructor with quotes and one with numbers. There is only the one
  with numbers here.
* C++ calibrates at the first use. The calibration runs in ``__init__`` here.
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.interpolations.zabr_formula import ZabrEvaluation
from pquantlib.math.interpolations.zabr_interpolation import ZabrInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.time.date import Date


class ZabrInterpolatedSmileSection(SmileSection):
    """Smile section fitted to market volatilities with ZABR.

    Args:
        option_date: option expiry date.
        forward: ATM forward.
        strikes: market strike grid. When ``has_floating_strikes`` is
            ``True`` these are offsets from the forward.
        vols: market vols (same length as strikes). When
            ``has_floating_strikes`` is ``True`` these are spreads over
            ``atm_volatility``.
        atm_volatility: ATM vol, needed for floating strikes only.
        has_floating_strikes: see ``strikes`` and ``vols``.
        alpha, beta, nu, rho, gamma: start values, ``None`` for the default rule.
        alpha_is_fixed .. gamma_is_fixed: pin a parameter at its start value.
        vega_weighted: weight the residuals with the Black vega.
        end_criteria, method: see
            :class:`~pquantlib.math.interpolations.xabr_interpolation.XabrInterpolation`.
        day_counter: turns ``option_date`` into the exercise time.
        reference_date: ``None`` selects the global evaluation date.
        evaluation: how the model volatilities are computed.
    """

    def __init__(
        self,
        *,
        option_date: Date,
        forward: float,
        strikes: Sequence[float],
        vols: Sequence[float],
        atm_volatility: float | None = None,
        has_floating_strikes: bool = False,
        alpha: float | None = None,
        beta: float | None = None,
        nu: float | None = None,
        rho: float | None = None,
        gamma: float | None = None,
        alpha_is_fixed: bool = False,
        beta_is_fixed: bool = False,
        nu_is_fixed: bool = False,
        rho_is_fixed: bool = False,
        gamma_is_fixed: bool = False,
        vega_weighted: bool = True,
        end_criteria: EndCriteria | None = None,
        method: OptimizationMethod | None = None,
        day_counter: DayCounter | None = None,
        reference_date: Date | None = None,
        evaluation: ZabrEvaluation = ZabrEvaluation.ShortMaturityLognormal,
    ) -> None:
        super().__init__(
            exercise_date=option_date,
            day_counter=day_counter if day_counter is not None else Actual365Fixed(),
            reference_date=reference_date,
        )
        self._forward: float = forward
        actual_strikes = [float(k) for k in strikes]
        actual_vols = [float(v) for v in vols]
        if has_floating_strikes:
            qassert.require(
                atm_volatility is not None, "has_floating_strikes requires atm_volatility"
            )
            assert atm_volatility is not None
            actual_strikes = [forward + k for k in actual_strikes]
            actual_vols = [atm_volatility + v for v in actual_vols]
        self._actual_strikes: list[float] = actual_strikes
        self._interp: ZabrInterpolation = ZabrInterpolation(
            actual_strikes,
            actual_vols,
            self.exercise_time(),
            forward,
            alpha=alpha,
            beta=beta,
            nu=nu,
            rho=rho,
            gamma=gamma,
            alpha_is_fixed=alpha_is_fixed,
            beta_is_fixed=beta_is_fixed,
            nu_is_fixed=nu_is_fixed,
            rho_is_fixed=rho_is_fixed,
            gamma_is_fixed=gamma_is_fixed,
            vega_weighted=vega_weighted,
            end_criteria=end_criteria,
            optimization_method=method,
            evaluation=evaluation,
        )

    # --- inspectors ---------------------------------------------------

    def alpha(self) -> float:
        return self._interp.alpha()

    def beta(self) -> float:
        return self._interp.beta()

    def nu(self) -> float:
        return self._interp.nu()

    def rho(self) -> float:
        return self._interp.rho()

    def gamma(self) -> float:
        return self._interp.gamma()

    def rms_error(self) -> float:
        return self._interp.rms_error()

    def max_error(self) -> float:
        return self._interp.max_error()

    def end_criteria(self) -> Type:
        return self._interp.end_criteria()

    def converged(self) -> bool:
        return self._interp.converged()

    def evaluation(self) -> ZabrEvaluation:
        return self._interp.evaluation()

    # --- SmileSection -------------------------------------------------

    def min_strike(self) -> float:
        return self._actual_strikes[0]

    def max_strike(self) -> float:
        return self._actual_strikes[-1]

    def atm_level(self) -> float:
        return self._forward

    def _volatility_impl(self, strike: float) -> float:
        return self._interp.value(strike)

    def _variance_impl(self, strike: float) -> float:
        v = self._interp.value(strike)
        return v * v * self.exercise_time()


__all__ = ["ZabrInterpolatedSmileSection"]
