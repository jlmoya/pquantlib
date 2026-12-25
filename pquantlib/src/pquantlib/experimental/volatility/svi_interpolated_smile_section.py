"""SviInterpolatedSmileSection — SVI fitted to the volatilities of one expiry.

# C++ parity: ql/experimental/volatility/sviinterpolatedsmilesection.{hpp,cpp} (v1.43).
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.experimental.volatility.svi_interpolation import SviInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.volatility.xabr_interpolated_smile_section import (
    XabrInterpolatedSmileSection,
)
from pquantlib.time.date import Date


class SviInterpolatedSmileSection(XabrInterpolatedSmileSection[SviInterpolation]):
    """Smile section fitted with raw SVI.

    ``a`` to ``m`` are start values, None for the default, and ``a_is_fixed`` to
    ``m_is_fixed`` keep them; see :class:`XabrInterpolatedSmileSection` for the rest.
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
        method: OptimizationMethod | None = None,
        day_counter: DayCounter | None = None,
        reference_date: Date | None = None,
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
        )
        self._params: tuple[float | None, ...] = (a, b, sigma, rho, m)
        self._is_fixed: tuple[bool, ...] = (
            a_is_fixed, b_is_fixed, sigma_is_fixed, rho_is_fixed, m_is_fixed,
        )

    def _fit(self, strikes: list[float], vols: list[float], forward: float) -> SviInterpolation:
        a, b, sigma, rho, m = self._params
        a_is_fixed, b_is_fixed, sigma_is_fixed, rho_is_fixed, m_is_fixed = self._is_fixed
        return SviInterpolation(
            strikes, vols, self.exercise_time(), forward,
            a, b, sigma, rho, m,
            a_is_fixed, b_is_fixed, sigma_is_fixed, rho_is_fixed, m_is_fixed,
            self._vega_weighted, self._end_criteria, self._method,
        )

    def a(self) -> float:
        return self._fitted().a()

    def b(self) -> float:
        return self._fitted().b()

    def sigma(self) -> float:
        return self._fitted().sigma()

    def rho(self) -> float:
        return self._fitted().rho()

    def m(self) -> float:
        return self._fitted().m()


__all__ = ["SviInterpolatedSmileSection"]
