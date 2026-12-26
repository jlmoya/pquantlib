"""LogNormalFwdRateEvolver — what the evolvers of log-normal forward rates have in common."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.driftcomputation.lmm_drift_calculator import LMMDriftCalculator
from pquantlib.models.marketmodels.evolvers.lognormal_rate_evolver import (
    LogNormalRateEvolver,
    sum_of_products,
)

if TYPE_CHECKING:
    from pquantlib.models.marketmodels.brownian_generator import BrownianGeneratorFactory
    from pquantlib.models.marketmodels.curve_state import CurveState
    from pquantlib.models.marketmodels.market_model import MarketModel


class LogNormalFwdRateEvolver(LogNormalRateEvolver[LMMDriftCalculator]):
    """Base of the evolvers of log-normal forward rates."""

    def __init__(
        self,
        market_model: MarketModel,
        factory: BrownianGeneratorFactory,
        numeraires: list[int],
        initial_step: int = 0,
    ) -> None:
        self._curve_state = LMMCurveState(market_model.evolution().rate_times())
        super().__init__(market_model, factory, numeraires, initial_step, LMMDriftCalculator)

    def _set_curve_state(self, rates: list[float]) -> None:
        self._curve_state.set_on_forward_rates(rates)

    def set_initial_state(self, curve_state: CurveState) -> None:
        forwards = curve_state.forward_rates()
        # C++ parity: setForwards.
        qassert.require(len(forwards) == self._number_of_rates, "mismatch between forwards and rateTimes")
        self._set_initial_rates(forwards)

    def current_state(self) -> CurveState:
        return self._curve_state


__all__ = ["LogNormalFwdRateEvolver", "sum_of_products"]
