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

from pquantlib.math.array import Array
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_evolver import LogNormalFwdRateEvolver


class LogNormalFwdRatePc(LogNormalFwdRateEvolver):
    """Predictor-corrector lognormal forward-rate evolver.

    # C++ parity: lognormalfwdratepc.hpp/.cpp LogNormalFwdRatePc.
    """

    def _evolve(self, step: int, brownians: Array, forwards: Array, log_forwards: Array) -> None:
        self._predict_and_correct(step, brownians, forwards, log_forwards)


__all__ = ["LogNormalFwdRatePc"]
