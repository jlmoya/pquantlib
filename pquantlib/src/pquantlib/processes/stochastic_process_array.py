"""StochasticProcessArray — N correlated 1-D processes as one N-D process.

# C++ parity: ql/processes/stochasticprocessarray.{hpp,cpp} (v1.42.1).

Wraps ``N`` ``StochasticProcess1D`` instances + an ``NxN`` correlation
matrix into a single ``StochasticProcess`` (multi-D).  Each step
takes ``N`` independent Brownian increments ``dw``, premultiplies by
the spectral-square-root of the correlation matrix to inject the
correlation, and feeds component ``dz[i]`` into ``processes[i].evolve``.

The C++ ``stdDeviation`` and ``diffusion`` return ``Matrix`` whose row ``i``
is ``sqrt_corr.row(i) * processes_[i]->...``.  We mirror that by scaling the
``sqrt_corr`` rows in-place.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math.matrix import matrix_product
from pquantlib.math.matrixutilities.pseudo_sqrt import SalvagingAlgorithm, pseudo_sqrt
from pquantlib.processes.stochastic_process import StochasticProcess
from pquantlib.processes.stochastic_process_1d import StochasticProcess1D
from pquantlib.time.date import Date
from pquantlib.time.time_grid import TimeGrid


class StochasticProcessArray(StochasticProcess):
    """N correlated 1-D processes packed into one N-D process.

    # C++ parity: ``class StochasticProcessArray : public StochasticProcess``.

    Args:
        processes: list of ``N`` ``StochasticProcess1D`` instances.
        correlation: ``N x N`` correlation matrix (numpy or list of lists).
    """

    def __init__(
        self,
        processes: Sequence[StochasticProcess1D],
        correlation: npt.NDArray[np.float64] | Sequence[Sequence[float]],
    ) -> None:
        super().__init__()
        qassert.require(len(processes) > 0, "no processes given")
        corr = np.asarray(correlation, dtype=np.float64)
        qassert.require(
            corr.shape[0] == len(processes),
            "mismatch between number of processes and size of correlation matrix",
        )
        for p in processes:
            # C++ does ``registerWith(process)`` on each — Python piggybacks
            # on the Observer Protocol; ``p.register_with(self)`` adds the
            # array as one of ``p``'s observers, so the array notifies its
            # downstream observers when any process notifies its observers.
            p.register_with(self)
        self._processes: list[StochasticProcess1D] = list(processes)
        self._sqrt_correlation: npt.NDArray[np.float64] = pseudo_sqrt(
            corr, SalvagingAlgorithm.SPECTRAL
        )

    # --- StochasticProcess interface -------------------------------------

    def size(self) -> int:
        """N — number of constituent 1-D processes.

        # C++ parity: ``StochasticProcessArray::size``.
        """
        return len(self._processes)

    def factors(self) -> int:
        """N — same as ``size`` (one factor per asset before correlation).

        # C++ parity: defaults from the base class (``size``).
        """
        return self.size()

    def initial_values(self) -> npt.NDArray[np.float64]:
        """``[x0_0, x0_1, ..., x0_{N-1}]``.

        # C++ parity: ``StochasticProcessArray::initialValues``.
        """
        return np.array(
            [p.x0() for p in self._processes],
            dtype=np.float64,
        )

    def drift(
        self,
        t: float,
        x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Component-wise drift.

        # C++ parity: ``StochasticProcessArray::drift``.
        """
        return np.array(
            [self._processes[i].drift_1d(t, float(x[i])) for i in range(self.size())],
            dtype=np.float64,
        )

    def diffusion(
        self,
        t: float,
        x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Diffusion matrix at ``(t, x)``.

        # C++ parity: ``StochasticProcessArray::diffusion`` —
        # row ``i`` of ``sqrt_correlation`` scaled by ``sigma_i``.
        """
        tmp = self._sqrt_correlation.copy()
        for i in range(self.size()):
            sigma_i = self._processes[i].diffusion_1d(t, float(x[i]))
            tmp[i, :] *= sigma_i
        return tmp

    def expectation(
        self,
        t0: float,
        x0: npt.NDArray[np.float64],
        dt: float,
    ) -> npt.NDArray[np.float64]:
        """Component-wise expectation.

        # C++ parity: ``StochasticProcessArray::expectation``.
        """
        return np.array(
            [
                self._processes[i].expectation_1d(t0, float(x0[i]), dt)
                for i in range(self.size())
            ],
            dtype=np.float64,
        )

    def std_deviation(
        self,
        t0: float,
        x0: npt.NDArray[np.float64],
        dt: float,
    ) -> npt.NDArray[np.float64]:
        """Standard-deviation matrix.

        # C++ parity: ``StochasticProcessArray::stdDeviation`` — row
        # ``i`` of ``sqrt_correlation`` scaled by ``stdDev_i``.
        """
        tmp = self._sqrt_correlation.copy()
        for i in range(self.size()):
            sigma_i = self._processes[i].std_deviation_1d(t0, float(x0[i]), dt)
            tmp[i, :] *= sigma_i
        return tmp

    def covariance(
        self,
        t0: float,
        x0: npt.NDArray[np.float64],
        dt: float,
    ) -> npt.NDArray[np.float64]:
        """Covariance matrix = ``stdDev * stdDev^T``.

        # C++ parity: ``StochasticProcessArray::covariance`` —
        # ``stdDeviation(t0, x0, dt) * transpose(stdDeviation(...))``.
        """
        s = self.std_deviation(t0, x0, dt)
        return matrix_product(s, s.T)

    def evolve(
        self,
        t0: float,
        x0: npt.NDArray[np.float64],
        dt: float,
        dw: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Evolve given a Brownian increment ``dw``.

        # C++ parity: ``StochasticProcessArray::evolve``. ``dw`` is the
        # vector of independent normals; ``dz = sqrt_correlation * dw``
        # is the correlated noise, and component ``i`` is forwarded to
        # ``processes[i].evolve(t0, x0[i], dt, dz[i])``.
        """
        dz = matrix_product(self._sqrt_correlation, dw)
        out = np.empty(self.size(), dtype=np.float64)
        for i in range(self.size()):
            out[i] = self._processes[i].evolve_1d(t0, float(x0[i]), dt, float(dz[i]))
        return out

    def evolve_path(self, time_grid: TimeGrid, dw: npt.NDArray[np.float64]) -> npt.NDArray[np.float64] | None:
        dz = matrix_product(self._sqrt_correlation, dw.reshape(-1, self.size()).T)
        paths: list[npt.NDArray[np.float64]] = []
        for process, increments in zip(self._processes, dz, strict=True):
            path = process.evolve_path(time_grid, increments)
            if path is None:
                return None
            paths.append(path[0])
        return np.array(paths)

    def apply(
        self,
        x0: npt.NDArray[np.float64],
        dx: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply component-wise via 1-D ``apply``.

        # C++ parity: ``StochasticProcessArray::apply``.
        """
        return np.array(
            [self._processes[i].apply_1d(float(x0[i]), float(dx[i])) for i in range(self.size())],
            dtype=np.float64,
        )

    def time(self, date: Date) -> float:
        """Year fraction for ``date`` — delegated to ``processes[0]``.

        # C++ parity: ``StochasticProcessArray::time`` — ``processes_[0]->time(d)``.
        """
        return self._processes[0].time(date)

    # --- inspectors ------------------------------------------------------

    def process(self, i: int) -> StochasticProcess1D:
        """Return the i-th constituent 1-D process.

        # C++ parity: ``StochasticProcessArray::process``.
        """
        return self._processes[i]

    def correlation(self) -> npt.NDArray[np.float64]:
        """Recover the (possibly salvaged) correlation matrix.

        # C++ parity: ``StochasticProcessArray::correlation`` —
        # ``sqrtCorrelation * transpose(sqrtCorrelation)``.
        """
        return matrix_product(self._sqrt_correlation, self._sqrt_correlation.T)


__all__ = ["StochasticProcessArray"]
