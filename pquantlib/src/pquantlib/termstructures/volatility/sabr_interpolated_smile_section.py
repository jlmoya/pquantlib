"""SabrInterpolatedSmileSection — SABR fitted to the volatilities of one expiry.

# C++ parity: ql/termstructures/volatility/sabrinterpolatedsmilesection.{hpp,cpp} (v1.43).
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.interpolations.sabr_interpolation import SABRInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.volatility.xabr_interpolated_smile_section import (
    XabrInterpolatedSmileSection,
)
from pquantlib.time.date import Date


class SabrInterpolatedSmileSection(XabrInterpolatedSmileSection[SABRInterpolation]):
    """Smile section fitted with SABR.

    ``alpha`` to ``rho`` are start values, None for the default, and ``alpha_is_fixed`` to
    ``rho_is_fixed`` keep them; see :class:`XabrInterpolatedSmileSection` for the rest.
    """

    def __init__(
        self,
        *,
        option_date: Date,
        forward: float | Quote,
        strikes: Sequence[float],
        vols: Sequence[float | Quote],
        atm_volatility: float | Quote | None = None,
        has_floating_strikes: bool = False,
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
        method: OptimizationMethod | None = None,
        day_counter: DayCounter | None = None,
        reference_date: Date | None = None,
        shift: float = 0.0,
    ) -> None:
        super().__init__(
            option_date=option_date,
            forward=forward,
            strikes=strikes,
            vols=vols,
            atm_volatility=atm_volatility,
            has_floating_strikes=has_floating_strikes,
            vega_weighted=vega_weighted,
            end_criteria=end_criteria,
            method=method,
            day_counter=day_counter,
            reference_date=reference_date,
            shift=shift,
        )
        self._params: tuple[float | None, ...] = (alpha, beta, nu, rho)
        self._is_fixed: tuple[bool, ...] = (alpha_is_fixed, beta_is_fixed, nu_is_fixed, rho_is_fixed)

    def _fit(self, strikes: list[float], vols: list[float], forward: float) -> SABRInterpolation:
        alpha, beta, nu, rho = self._params
        alpha_is_fixed, beta_is_fixed, nu_is_fixed, rho_is_fixed = self._is_fixed
        return SABRInterpolation(
            strikes, vols, self.exercise_time(), forward,
            alpha, beta, nu, rho,
            alpha_is_fixed, beta_is_fixed, nu_is_fixed, rho_is_fixed,
            self._vega_weighted, self._end_criteria, self._method,
            shift=self.shift(),
        )

    def alpha(self) -> float:
        return self._fitted().alpha()

    def beta(self) -> float:
        return self._fitted().beta()

    def nu(self) -> float:
        return self._fitted().nu()

    def rho(self) -> float:
        return self._fitted().rho()


__all__ = ["SabrInterpolatedSmileSection"]
