"""LogNormalFwdRateiBalland — interpolated-Balland forward-rate evolver.

# C++ parity: ql/models/marketmodels/evolvers/lognormalfwdrateiballand.{hpp,cpp}
# (v1.42.1). The C++ class is spelled ``LogNormalFwdRateiBalland`` (lowercase
# ``i``); pquantlib uses the idiomatic ``LogNormalFwdRateiBalland``.

Requires the terminal measure. Like the iterative predictor-corrector evolver,
but the running quantity ``g_`` is built from the Balland geometric-mean
forward ``blFwd = sqrt(f_i^0 * f_i)`` (initial x evolved) rather than the
evolved forward directly. Evolves backward from the last rate to the first
alive rate; the last rate has no corrector drift.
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


class LogNormalFwdRateiBalland(LogNormalFwdRateEvolver):
    """Interpolated-Balland forward-rate evolver (terminal measure).

    # C++ parity: lognormalfwdrateiballand.hpp/.cpp LogNormalFwdRateiBalland.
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
            "terminal measure required for iBalland ",
        )
        self._rate_taus = market_model.evolution().rate_taus()
        self._covariances: list[list[list[float]]] = [
            market_model.covariance(j).tolist() for j in range(self._steps)
        ]

    def _evolve(self, step: int, brownians: Array, forwards: Array, log_forwards: Array) -> None:
        # we're going from T1 to T2.
        alive = self._alive[step]
        n = self._number_of_rates
        covariance = self._covariances[step]
        fixed_drifts = self._fixed_drifts[step]
        diffusion = sum_of_products(self._pseudo_roots[step], brownians)
        g = np.zeros_like(forwards)
        # The last rate has no corrector drift.
        for i in range(n - 1, alive - 1, -1):
            tau = self._rate_taus[i]
            drifts2 = np.zeros(forwards.shape[1])
            for j in range(i + 1, n):
                drifts2 -= g[j] * covariance[i][j]
            log_forwards[i] += drifts2 + fixed_drifts[i]
            log_forwards[i] += diffusion[i]
            forwards[i] = elementwise.exp(log_forwards[i]) - self._displacements[i]
            mean = np.sqrt(self._initial_rates[i] * forwards[i])
            g[i] = tau * (mean + self._displacements[i]) / (1.0 + tau * mean)


__all__ = ["LogNormalFwdRateiBalland"]
