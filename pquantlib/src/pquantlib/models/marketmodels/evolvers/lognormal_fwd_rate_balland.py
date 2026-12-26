"""LogNormalFwdRateBalland — Balland-drift forward-rate evolver.

# C++ parity: ql/models/marketmodels/evolvers/lognormalfwdrateballand.{hpp,cpp}
# (v1.42.1).

A predictor-corrector variant using Balland's drift approximation: after the
predictor step the forwards are replaced by the geometric mean
``sqrt(f_i * f_i^0)`` of the predicted and initial forward before the corrector
drift ``D2`` is computed, and the correction applies the full ``D2 - D1`` (not
the half-step ``(D2 - D1) / 2`` of the plain PC evolver).
"""

from __future__ import annotations

import numpy as np

from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_evolver import (
    LogNormalFwdRateEvolver,
    sum_of_products,
)


class LogNormalFwdRateBalland(LogNormalFwdRateEvolver):
    """Balland-drift forward-rate evolver.

    # C++ parity: lognormalfwdrateballand.hpp/.cpp LogNormalFwdRateBalland.
    """

    def _evolve(self, step: int, brownians: Array, forwards: Array, log_forwards: Array) -> None:
        # we're going from T1 to T2.
        alive = self._alive[step]
        displacements = self._displacements[alive:]

        # a) compute drifts D1 at T1.
        drifts1 = self._drifts(step, forwards)[alive:]

        logs = log_forwards[alive:]
        logs += drifts1 + self._fixed_drifts[step][alive:]
        logs += sum_of_products(self._pseudo_roots[step][alive:], brownians)
        predicted = elementwise.exp(logs) - displacements

        # Balland: the corrector drift is that of the geometric mean of the predicted and the initial forwards.
        forwards[alive:] = np.sqrt(predicted * self._initial_rates[alive:])
        drifts2 = self._calculators[step].compute_paths(forwards)[alive:]

        logs += drifts2 - drifts1
        forwards[alive:] = elementwise.exp(logs) - displacements


__all__ = ["LogNormalFwdRateBalland"]
