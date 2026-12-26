"""LogNormalFwdRateIpc — iterative predictor-corrector forward-rate evolver.

# C++ parity: ql/models/marketmodels/evolvers/lognormalfwdrateipc.{hpp,cpp}
# (v1.42.1).

Requires the terminal measure. Evolves the log-forwards backward from the last
rate down to the first alive rate, building the predictor drift ``drifts2``
incrementally from the running quantity ``g_[j] = tau_j (f_j + d_j) /
(1 + tau_j f_j)`` and the per-step covariance matrix ``C``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pquantlib import qassert
from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.models.marketmodels.evolution_description import is_in_terminal_measure
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_evolver import (
    LogNormalFwdRateEvolver,
    sum_of_products,
)

if TYPE_CHECKING:
    from pquantlib.models.marketmodels.brownian_generator import BrownianGeneratorFactory
    from pquantlib.models.marketmodels.market_model import MarketModel


class LogNormalFwdRateIpc(LogNormalFwdRateEvolver):
    """Iterative predictor-corrector forward-rate evolver (terminal measure).

    # C++ parity: lognormalfwdrateipc.hpp/.cpp LogNormalFwdRateIpc.
    """

    def __init__(
        self,
        market_model: MarketModel,
        factory: BrownianGeneratorFactory,
        numeraires: list[int],
        initial_step: int = 0,
    ) -> None:
        super().__init__(market_model, factory, numeraires, initial_step)
        qassert.require(
            is_in_terminal_measure(market_model.evolution(), numeraires),
            "terminal measure required for ipc ",
        )
        self._rate_taus = market_model.evolution().rate_taus()
        self._covariances: list[list[list[float]]] = [
            market_model.covariance(j).tolist() for j in range(self._steps)
        ]

    def _evolve(self, step: int, brownians: Array, forwards: Array, log_forwards: Array) -> None:
        # we're going from T1 to T2.
        alive = self._alive[step]
        n = self._number_of_rates

        # a) compute drifts D1 at T1, without the reduction of factors.
        if step > self._initial_step:
            drifts1 = self._calculators[step].compute_plain_paths(forwards)
        else:
            drifts1 = np.broadcast_to(self._initial_drifts, forwards.shape)

        covariance = self._covariances[step]
        fixed_drifts = self._fixed_drifts[step]
        diffusion = sum_of_products(self._pseudo_roots[step], brownians)
        g = np.zeros_like(forwards)
        for i in range(n - 1, alive - 1, -1):
            tau = self._rate_taus[i]
            drifts2 = np.zeros(forwards.shape[1])
            for j in range(i + 1, n):
                drifts2 -= g[j] * covariance[i][j]
            log_forwards[i] += 0.5 * (drifts1[i] + drifts2) + fixed_drifts[i]
            log_forwards[i] += diffusion[i]
            forwards[i] = elementwise.exp(log_forwards[i]) - self._displacements[i]
            g[i] = tau * (forwards[i] + self._displacements[i]) / (1.0 + tau * forwards[i])


__all__ = ["LogNormalFwdRateIpc"]
