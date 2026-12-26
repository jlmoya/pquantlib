"""LogNormalCotSwapRatePc — coterminal-swap-rate predictor-corrector evolver.

# C++ parity: ql/models/marketmodels/evolvers/lognormalcotswapratepc.{hpp,cpp}
# (v1.42.1).

Predictor-corrector evolver for the coterminal-swap market model: the state
variables are the coterminal swap rates (all swaps share the final payment
date), evolved in log coordinates under the ``SMMDriftCalculator`` drift. The
intermediate ``CoterminalSwapCurveState`` is refreshed after the predictor
step so the corrector drift sees the predicted swap rates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.models.marketmodels.curvestates.coterminal_swap_curve_state import CoterminalSwapCurveState
from pquantlib.models.marketmodels.driftcomputation.smm_drift_calculator import SMMDriftCalculator
from pquantlib.models.marketmodels.evolvers.lognormal_rate_evolver import LogNormalRateEvolver

if TYPE_CHECKING:
    from pquantlib.math.array import Array
    from pquantlib.models.marketmodels.brownian_generator import BrownianGeneratorFactory
    from pquantlib.models.marketmodels.curve_state import CurveState
    from pquantlib.models.marketmodels.market_model import MarketModel


class LogNormalCotSwapRatePc(LogNormalRateEvolver[SMMDriftCalculator]):
    """Coterminal-swap-rate predictor-corrector evolver.

    # C++ parity: lognormalcotswapratepc.hpp/.cpp LogNormalCotSwapRatePc.
    """

    def __init__(
        self,
        market_model: MarketModel,
        factory: BrownianGeneratorFactory,
        numeraires: list[int],
        initial_step: int = 0,
    ) -> None:
        self._curve_state = CoterminalSwapCurveState(market_model.evolution().rate_times())
        super().__init__(market_model, factory, numeraires, initial_step, SMMDriftCalculator)
        self._set_curve_state(market_model.initial_rates())

    def _evolve(self, step: int, brownians: Array, rates: Array, log_rates: Array) -> None:
        self._predict_and_correct(step, brownians, rates, log_rates)

    def _set_curve_state(self, rates: list[float]) -> None:
        self._curve_state.set_on_coterminal_swap_rates(rates)

    def set_initial_state(self, curve_state: CurveState) -> None:
        # C++ parity: setInitialState casts to a CoterminalSwapCurveState.
        if not isinstance(curve_state, CoterminalSwapCurveState):
            qassert.fail("CoterminalSwapCurveState required")
        swap_rates = curve_state.coterminal_swap_rates()
        # C++ parity: setCoterminalSwapRates.
        qassert.require(len(swap_rates) == self._number_of_rates, "mismatch between swapRates and rateTimes")
        self._set_initial_rates(swap_rates)
        self._set_curve_state(swap_rates)

    def current_state(self) -> CurveState:
        return self._curve_state
