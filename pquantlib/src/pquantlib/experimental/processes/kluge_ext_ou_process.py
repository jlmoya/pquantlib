"""KlugeExtOUProcess — correlated Kluge + extended OU two-asset process.

# C++ parity: ql/experimental/processes/klugeextouprocess.{hpp,cpp}
# (v1.44.1).

Three-factor model with two correlated asset-spot processes
(electricity ``P`` modelled as Kluge ``ExtOUWithJumps``; gas ``G``
modelled as ``ExtendedOU``):

    P_t = exp(p_t + X_t + Y_t)    G_t = exp(g_t + U_t)
    dX_t = -a X_t dt + sigma_x dW_t^x
    dY_t = -b Y_t dt + J_t dN_t       omega(J) = eta * exp(-eta * J)
    dU_t = -k U_t dt + sigma_u dW_t^u
    rho = corr(dW_t^x, dW_t^u)

The state is ``[x, y, u]``. A step of a path takes four normal draws: the
three of the Kluge process, and one for the part of ``W^u`` that is
independent of ``W^x``.
"""

from __future__ import annotations

from typing import final

import numpy as np

from pquantlib.experimental.processes.ext_ou_with_jumps_process import (
    ExtOUWithJumpsProcess,
)
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix
from pquantlib.processes.stochastic_process import StochasticProcess


@final
class KlugeExtOUProcess(StochasticProcess):
    """Two-asset Kluge + extended-OU correlated process.

    # C++ parity: ``class KlugeExtOUProcess : public StochasticProcess``
    # in klugeextouprocess.hpp:56.

    Parameters
    ----------
    rho
        Correlation between the two Brownian motions.
    kluge
        ExtOUWithJumps process for the electricity factor ``P``.
    ext_ou
        ExtendedOU process for the gas factor ``G``.
    """

    __slots__ = ("_ext_ou", "_kluge", "_rho", "_sqrt_m_rho")

    def __init__(
        self,
        rho: float,
        kluge: ExtOUWithJumpsProcess,
        ext_ou: ExtendedOrnsteinUhlenbeckProcess,
    ) -> None:
        super().__init__()
        self._rho: float = float(rho)
        self._sqrt_m_rho: float = ieee.sqrt(1.0 - self._rho * self._rho)
        self._kluge: ExtOUWithJumpsProcess = kluge
        self._ext_ou: ExtendedOrnsteinUhlenbeckProcess = ext_ou

    def rho(self) -> float:
        # C++ parity: rho().
        return self._rho

    def get_kluge_process(self) -> ExtOUWithJumpsProcess:
        # C++ parity: getKlugeProcess().
        return self._kluge

    def size(self) -> int:
        """Number of state variables.

        # C++ parity: ``KlugeExtOUProcess::size`` -> klugeProcess_->size() + 1
        # (klugeextouprocess.cpp:38-40).
        """
        return self._kluge.size() + 1

    def factors(self) -> int:
        """Number of driving factors.

        # C++ parity: ``KlugeExtOUProcess::factors``
        # (klugeextouprocess.cpp:42-44).
        """
        return self._kluge.factors() + 1

    def initial_values(self) -> Array:
        """``[x0, y0, u0]`` — the Kluge state followed by the ExtOU factor.

        # C++ parity: ``KlugeExtOUProcess::initialValues``
        # (klugeextouprocess.cpp:46-53).
        """
        return np.append(self._kluge.initial_values(), self._ext_ou.x0())

    def drift(self, t: float, x: Array) -> Array:
        """# C++ parity: ``KlugeExtOUProcess::drift`` (klugeextouprocess.cpp:55-62)."""
        return np.append(self._kluge.drift(t, x), self._ext_ou.drift_1d(t, float(x[-1])))

    def diffusion(self, t: float, x: Array) -> Matrix:
        """The Brownian part; the jumps are not in it.

        # C++ parity: ``KlugeExtOUProcess::diffusion`` (klugeextouprocess.cpp:64-74). The entries of ``U`` are in the
        # last row, and its own increment in the last column. C++ has ``size()`` and ``factors()`` as their indices,
        # which are one too large: it writes them behind the end of the matrix, and the last row stays zero.
        """
        result = np.zeros((self.size(), self.factors()), dtype=np.float64)
        volatility = self._ext_ou.diffusion_1d(t, float(x[-1]))
        result[0, 0] = self._kluge.diffusion(t, x)[0, 0]
        result[-1, 0] = self._rho * volatility
        result[-1, -1] = self._sqrt_m_rho * volatility
        return result

    def evolve(self, t0: float, x0: Array, dt: float, dw: Array) -> Array:
        """# C++ parity: ``KlugeExtOUProcess::evolve`` (klugeextouprocess.cpp:76-87)."""
        dz = float(dw[-1]) * self._sqrt_m_rho + float(dw[0]) * self._rho
        return np.append(self._kluge.evolve(t0, x0, dt, dw), self._ext_ou.evolve_1d(t0, float(x0[-1]), dt, dz))

    def evolves_many_paths(self) -> bool:
        return True

    def evolve_paths(self, t0: float, x0: Array, dt: float, dw: Array) -> Array:
        dz = dw[-1] * self._sqrt_m_rho + dw[0] * self._rho
        power = self._kluge.evolve_paths(t0, x0, dt, dw)
        gas = self._ext_ou.evolve_paths(t0, x0[-1], dt, dz)
        return np.vstack((power, gas))

    def get_ext_ou_process(self) -> ExtendedOrnsteinUhlenbeckProcess:
        # C++ parity: getExtOUProcess().
        return self._ext_ou


__all__ = ["KlugeExtOUProcess"]
