"""LogNormalCmSwapRatePc — constant-maturity-swap-rate PC evolver.

# C++ parity: ql/models/marketmodels/evolvers/lognormalcmswapratepc.{hpp,cpp}
# (v1.42.1).

Predictor-corrector evolver for the constant-maturity-swap (CMS) market model:
the state variables are CM swap rates each spanning ``spanning_forwards``
forward rates, evolved in log coordinates under the ``CMSMMDriftCalculator``
drift over a ``CMSwapCurveState``.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.models.marketmodels.curvestates.cm_swap_curve_state import CMSwapCurveState
from pquantlib.models.marketmodels.driftcomputation.cms_mm_drift_calculator import CMSMMDriftCalculator
from pquantlib.models.marketmodels.evolvers.lognormal_rate_evolver import LogNormalRateEvolver

if TYPE_CHECKING:
    from pquantlib.math.array import Array
    from pquantlib.models.marketmodels.brownian_generator import BrownianGeneratorFactory
    from pquantlib.models.marketmodels.curve_state import CurveState
    from pquantlib.models.marketmodels.market_model import MarketModel


class LogNormalCmSwapRatePc(LogNormalRateEvolver[CMSMMDriftCalculator]):
    """Constant-maturity-swap-rate predictor-corrector evolver.

    # C++ parity: lognormalcmswapratepc.hpp/.cpp LogNormalCmSwapRatePc.
    """

    def __init__(
        self,
        spanning_forwards: int,
        market_model: MarketModel,
        factory: BrownianGeneratorFactory,
        numeraires: list[int],
        initial_step: int = 0,
    ) -> None:
        self._spanning_forwards = spanning_forwards
        self._curve_state = CMSwapCurveState(market_model.evolution().rate_times(), spanning_forwards)
        calculator = partial(CMSMMDriftCalculator, spanning_fwds=spanning_forwards)
        super().__init__(market_model, factory, numeraires, initial_step, calculator)
        self._set_curve_state(market_model.initial_rates())

    def _evolve(self, step: int, brownians: Array, rates: Array, log_rates: Array) -> None:
        self._predict_and_correct(step, brownians, rates, log_rates)

    def _set_curve_state(self, rates: list[float]) -> None:
        self._curve_state.set_on_cm_swap_rates(rates)

    def set_initial_state(self, curve_state: CurveState) -> None:
        # C++ parity: setInitialState casts to a CMSwapCurveState.
        if not isinstance(curve_state, CMSwapCurveState):
            qassert.fail("CMSwapCurveState required")
        swap_rates = curve_state.cm_swap_rates(self._spanning_forwards)
        # C++ parity: setCMSwapRates.
        qassert.require(len(swap_rates) == self._number_of_rates, "mismatch between swapRates and rateTimes")
        self._set_initial_rates(swap_rates)
        self._set_curve_state(swap_rates)

    def current_state(self) -> CurveState:
        return self._curve_state
