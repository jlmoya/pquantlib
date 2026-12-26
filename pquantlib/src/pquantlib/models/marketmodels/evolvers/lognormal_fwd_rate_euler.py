"""LogNormalFwdRateEuler — Euler lognormal forward-rate evolver.

# C++ parity: ql/models/marketmodels/evolvers/lognormalfwdrateeuler.{hpp,cpp}
# (v1.42.1).

Same as the predictor-corrector evolver with the two corrector steps dropped:
a single Euler step using the drift ``D1`` at ``T1`` plus the fixed Ito drift +
the pseudo-root diffusion.
"""

from __future__ import annotations

from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_evolver import (
    LogNormalFwdRateEvolver,
    sum_of_products,
)


class LogNormalFwdRateEuler(LogNormalFwdRateEvolver):
    """Euler lognormal forward-rate evolver.

    # C++ parity: lognormalfwdrateeuler.hpp/.cpp LogNormalFwdRateEuler.
    """

    def browniansThisStep(self) -> list[float]:  # noqa: N802
        """The Gaussian increments used in the most recent step (pathwise vegas).

        # C++ parity: LogNormalFwdRateEuler::browniansThisStep.
        """
        step = self._current_step - 1 - self._initial_step
        return self._brownians[step][:, self._current_path].tolist()

    def _evolve(self, step: int, brownians: Array, forwards: Array, log_forwards: Array) -> None:
        # we're going from T1 to T2, with a single Euler step.
        alive = self._alive[step]
        logs = log_forwards[alive:]
        logs += self._drifts(step, forwards)[alive:] + self._fixed_drifts[step][alive:]
        logs += sum_of_products(self._pseudo_roots[step][alive:], brownians)
        forwards[alive:] = elementwise.exp(logs) - self._displacements[alive:]


__all__ = ["LogNormalFwdRateEuler"]
