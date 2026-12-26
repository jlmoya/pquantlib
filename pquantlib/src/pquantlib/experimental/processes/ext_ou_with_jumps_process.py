"""ExtOUWithJumpsProcess — extended OU plus exponential jumps (Kluge).

# C++ parity: ql/experimental/processes/extouwithjumpsprocess.{hpp,cpp}
# (v1.44.1).

Two-factor model: log-spot ``S = exp(X_t + Y_t)`` with

* ``X`` — ExtendedOU process (slow mean reversion).
* ``Y`` — jump process: ``dY_t = -beta * Y_t dt + J_t * dN_t`` with
  ``omega(J) = eta * exp(-eta * J)`` and Poisson intensity
  ``jumpIntensity``.

A step of a path takes three normal draws: the Brownian increment of ``X``,
the time until the next jump, and the size of the jump.
"""

from __future__ import annotations

from typing import final

import numpy as np

from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.matrix import Matrix
from pquantlib.processes.stochastic_process import StochasticProcess


@final
class ExtOUWithJumpsProcess(StochasticProcess):
    """Extended-OU + exponential-jump process.

    # C++ parity: ``class ExtOUWithJumpsProcess : public StochasticProcess``
    # in extouwithjumpsprocess.hpp:59.

    As in C++ the parameters are not checked.

    Parameters
    ----------
    process
        ExtendedOU process for the ``X`` factor.
    y0
        Initial value of the jump factor ``Y``.
    beta
        Mean-reversion speed of ``Y``.
    jump_intensity
        Poisson intensity ``lambda``.
    eta
        Rate of the exponential jump-size distribution.
    """

    __slots__ = ("_beta", "_cumulative_normal", "_eta", "_jump_intensity", "_ou_process", "_y0")

    def __init__(
        self,
        process: ExtendedOrnsteinUhlenbeckProcess,
        y0: float,
        beta: float,
        jump_intensity: float,
        eta: float,
    ) -> None:
        super().__init__()
        self._ou_process: ExtendedOrnsteinUhlenbeckProcess = process
        self._y0: float = float(y0)
        self._beta: float = float(beta)
        self._jump_intensity: float = float(jump_intensity)
        self._eta: float = float(eta)
        self._cumulative_normal: CumulativeNormalDistribution = CumulativeNormalDistribution()

    def get_extended_ornstein_uhlenbeck_process(self) -> ExtendedOrnsteinUhlenbeckProcess:
        # C++ parity: getExtendedOrnsteinUhlenbeckProcess().
        return self._ou_process

    def beta(self) -> float:
        # C++ parity: beta().
        return self._beta

    def eta(self) -> float:
        # C++ parity: eta().
        return self._eta

    def jump_intensity(self) -> float:
        # C++ parity: jumpIntensity().
        return self._jump_intensity

    def y0(self) -> float:
        """Initial value of ``Y``."""
        return self._y0

    def size(self) -> int:
        """Number of state variables.

        # C++ parity: ``ExtOUWithJumpsProcess::size`` -> 2
        # (extouwithjumpsprocess.cpp:41-43).
        """
        return 2

    def factors(self) -> int:
        """Number of driving factors.

        # C++ parity: ``ExtOUWithJumpsProcess::factors`` -> 3
        # (extouwithjumpsprocess.cpp:44-46).
        """
        return 3

    def initial_values(self) -> Array:
        """``[x0, y0]``.

        # C++ parity: ``ExtOUWithJumpsProcess::initialValues``
        # (extouwithjumpsprocess.cpp:61-66).
        """
        return np.array([self._ou_process.x0(), self._y0], dtype=np.float64)

    def drift(self, t: float, x: Array) -> Array:
        """# C++ parity: ``ExtOUWithJumpsProcess::drift`` (extouwithjumpsprocess.cpp:68-73)."""
        return np.array([self._ou_process.drift_1d(t, float(x[0])), -self._beta * float(x[1])], dtype=np.float64)

    def diffusion(self, t: float, x: Array) -> Matrix:
        """# C++ parity: ``ExtOUWithJumpsProcess::diffusion`` (extouwithjumpsprocess.cpp:75-80).

        Two columns, although there are three factors: the jumps are not a diffusion.
        """
        result = np.zeros((2, 2), dtype=np.float64)
        result[0, 0] = self._ou_process.diffusion_1d(t, float(x[0]))
        return result

    def evolve(self, t0: float, x0: Array, dt: float, dw: Array) -> Array:
        """# C++ parity: ``ExtOUWithJumpsProcess::evolve`` (extouwithjumpsprocess.cpp:82-101).

        At most one jump in a step, at its end.
        """
        level = self._ou_process.evolve_1d(t0, float(x0[0]), dt, float(dw[0]))
        jumps = float(x0[1]) * ieee.exp(-self._beta * dt)
        interarrival = ieee.divide(-1.0, self._jump_intensity) * ieee.log(self._uniform(dw[1]))
        if interarrival < dt:
            jumps += ieee.divide(-1.0, self._eta) * ieee.log(self._uniform(dw[2]))
        return np.array([level, jumps], dtype=np.float64)

    def _uniform(self, dw: float) -> float:
        """The probability of a normal draw, kept away from zero and one."""
        return max(QL_EPSILON, min(self._cumulative_normal(float(dw)), 1.0 - QL_EPSILON))


__all__ = ["ExtOUWithJumpsProcess"]
