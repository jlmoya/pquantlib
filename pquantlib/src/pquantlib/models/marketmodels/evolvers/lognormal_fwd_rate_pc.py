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

from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_evolver import (
    LogNormalFwdRateEvolver,
    sum_of_products,
)


class LogNormalFwdRatePc(LogNormalFwdRateEvolver):
    """Predictor-corrector lognormal forward-rate evolver.

    # C++ parity: lognormalfwdratepc.hpp/.cpp LogNormalFwdRatePc.
    """

    def _evolve(self, step: int, brownians: Array, forwards: Array, log_forwards: Array) -> None:
        # we're going from T1 to T2.
        alive = self._alive[step]
        displacements = self._displacements[alive:]

        # a) compute drifts D1 at T1.
        drifts1 = self._drifts(step, forwards)[alive:]

        # b) evolve forwards up to T2 using D1.
        logs = log_forwards[alive:]
        logs += drifts1 + self._fixed_drifts[step][alive:]
        logs += sum_of_products(self._pseudo_roots[step][alive:], brownians)
        forwards[alive:] = elementwise.exp(logs) - displacements

        # c) recompute drifts D2 using the predicted forwards.
        drifts2 = self._calculators[step].compute_paths(forwards)[alive:]

        # d) correct forwards using both drifts.
        logs += (drifts2 - drifts1) / 2.0
        forwards[alive:] = elementwise.exp(logs) - displacements


__all__ = ["LogNormalFwdRatePc"]
