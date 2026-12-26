"""LogNormalFwdRatePc — predictor-corrector lognormal forward-rate evolver.

# C++ parity: ql/models/marketmodels/evolvers/lognormalfwdratepc.{hpp,cpp}
# (v1.42.1).

The canonical BGM evolver. Each step advances the log-forwards from ``T1`` to
``T2`` by:

1. computing the drift ``D1`` at ``T1`` (``LMMDriftCalculator``);
2. evolving the log-forwards with ``D1`` + the fixed Ito ``-0.5 sigma^2`` drift
   + the pseudo-root diffusion ``A . Z``;
3. recomputing the drift ``D2`` at the predicted forwards;
4. correcting the log-forwards by ``(D2 - D1) / 2``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import inner_product
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.driftcomputation.lmm_drift_calculator import (
    LMMDriftCalculator,
)
from pquantlib.models.marketmodels.evolution_description import check_compatibility
from pquantlib.models.marketmodels.evolver import MarketModelEvolver

if TYPE_CHECKING:
    from pquantlib.models.marketmodels.brownian_generator import (
        BrownianGeneratorFactory,
    )
    from pquantlib.models.marketmodels.curve_state import CurveState
    from pquantlib.models.marketmodels.market_model import MarketModel


class LogNormalFwdRatePc(MarketModelEvolver):
    """Predictor-corrector lognormal forward-rate evolver.

    # C++ parity: lognormalfwdratepc.hpp/.cpp LogNormalFwdRatePc.
    """

    def __init__(
        self,
        market_model: MarketModel,
        factory: BrownianGeneratorFactory,
        numeraires: list[int],
        initial_step: int = 0,
    ) -> None:
        self._market_model = market_model
        self._numeraires = list(numeraires)
        self._initial_step = initial_step
        self._number_of_rates = market_model.number_of_rates()
        self._number_of_factors = market_model.number_of_factors()
        self._curve_state = LMMCurveState(market_model.evolution().rate_times())
        self._forwards = list(market_model.initial_rates())
        self._displacements = list(market_model.displacements())
        n = self._number_of_rates
        self._log_forwards = [0.0] * n
        self._initial_log_forwards = [0.0] * n
        self._drifts1 = [0.0] * n
        self._drifts2 = [0.0] * n
        self._initial_drifts = [0.0] * n
        self._brownians = [0.0] * self._number_of_factors
        self._alive = market_model.evolution().first_alive_rate()

        check_compatibility(market_model.evolution(), numeraires)

        steps = market_model.evolution().number_of_steps()
        self._generator = factory.create(self._number_of_factors, steps - initial_step)
        self._current_step = initial_step

        # Of each step the rows of the matrix.
        self._pseudo_roots: list[list[list[float]]] = []
        self._calculators: list[LMMDriftCalculator] = []
        self._fixed_drifts: list[list[float]] = []
        rate_taus = market_model.evolution().rate_taus()
        for j in range(steps):
            a = market_model.pseudo_root(j)
            self._pseudo_roots.append(a.tolist())
            self._calculators.append(
                LMMDriftCalculator(
                    a, self._displacements, rate_taus, numeraires[j], self._alive[j]
                )
            )
            # fixed[k] = -0.5 * (A.row(k) . A.row(k)) = -0.5 * variance_k.
            variances = [inner_product(row, row) for row in self._pseudo_roots[j]]
            self._fixed_drifts.append([-0.5 * v for v in variances])

        self._set_forwards(list(market_model.initial_rates()))

    def numeraires(self) -> list[int]:
        return self._numeraires

    def _set_forwards(self, forwards: list[float]) -> None:
        # C++ parity: LogNormalFwdRatePc::setForwards.
        qassert.require(
            len(forwards) == self._number_of_rates,
            "mismatch between forwards and rateTimes",
        )
        for i in range(self._number_of_rates):
            self._initial_log_forwards[i] = ieee.log(forwards[i] + self._displacements[i])
        self._calculators[self._initial_step].compute(forwards, self._initial_drifts)

    def set_initial_state(self, curve_state: CurveState) -> None:
        self._set_forwards(curve_state.forward_rates())

    def start_new_path(self) -> float:
        self._current_step = self._initial_step
        self._log_forwards[:] = self._initial_log_forwards
        return self._generator.next_path()

    def advance_step(self) -> float:
        # we're going from T1 to T2.

        # a) compute drifts D1 at T1.
        if self._current_step > self._initial_step:
            self._calculators[self._current_step].compute(self._forwards, self._drifts1)
        else:
            self._drifts1[:] = self._initial_drifts

        # b) evolve forwards up to T2 using D1.
        weight = self._generator.next_step(self._brownians)
        a = self._pseudo_roots[self._current_step]
        fixed_drift = self._fixed_drifts[self._current_step]

        alive = self._alive[self._current_step]
        for i in range(alive, self._number_of_rates):
            self._log_forwards[i] += self._drifts1[i] + fixed_drift[i]
            self._log_forwards[i] += inner_product(a[i], self._brownians)
            self._forwards[i] = ieee.exp(self._log_forwards[i]) - self._displacements[i]

        # c) recompute drifts D2 using the predicted forwards.
        self._calculators[self._current_step].compute(self._forwards, self._drifts2)

        # d) correct forwards using both drifts.
        for i in range(alive, self._number_of_rates):
            self._log_forwards[i] += (self._drifts2[i] - self._drifts1[i]) / 2.0
            self._forwards[i] = ieee.exp(self._log_forwards[i]) - self._displacements[i]

        # e) update curve state.
        self._curve_state.set_on_forward_rates(self._forwards)

        self._current_step += 1
        return weight

    def current_step(self) -> int:
        return self._current_step

    def current_state(self) -> CurveState:
        return self._curve_state
