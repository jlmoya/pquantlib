"""MultiPathGenerator — multi-asset MC path generation.

# C++ parity: ql/methods/montecarlo/multipathgenerator.hpp (v1.42.1) —
# ``template <class GSG> class MultiPathGenerator``.

Used for multi-D processes (Heston, G2) where each step needs
``factors`` independent Gaussians.  The Gaussian sequence generator
emits dim = ``factors * (time_grid.size() - 1)`` independent normal
variates per draw; the path generator slices them ``factors`` at a
time and feeds them into ``process.evolve(t, x, dt, dw)``.

Brownian bridge is *not* supported in the multi-D case in C++ —
``QL_FAIL("Brownian bridge not supported")``.  The Python port
preserves that behavior.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Final, TypeGuard

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.randomnumbers.inverse_cumulative_rsg import InverseCumulativeRsg
from pquantlib.math.randomnumbers.random_number_generator import SequenceSample, UniformSequenceGenerator
from pquantlib.methods.montecarlo.multi_path import MultiPath
from pquantlib.methods.montecarlo.path_generator import GaussianSequenceGeneratorProtocol
from pquantlib.processes.stochastic_process import StochasticProcess
from pquantlib.time.time_grid import TimeGrid

# How many paths are evolved together: at first few, since perhaps no more are needed.
_FIRST_PATHS_AT_ONCE: Final[int] = 16
_PATHS_AT_ONCE: Final[int] = 256


def _draws_many_sequences(
    generator: GaussianSequenceGeneratorProtocol,
) -> TypeGuard[InverseCumulativeRsg[UniformSequenceGenerator]]:
    return isinstance(generator, InverseCumulativeRsg)


@dataclass(frozen=True, slots=True)
class MultiPathSample:
    """One sampled (MultiPath, weight) pair.

    # C++ parity: ``Sample<MultiPath>`` (sample.hpp).
    """

    value: MultiPath
    weight: float = 1.0


class MultiPathGenerator:
    """Multi-asset MC path generator over an n-D process.

    # C++ parity: ``MultiPathGenerator<GSG>`` (multipathgenerator.hpp).

    A process that ``evolves_many_paths`` gets the current path together with some of the next
    ones. The paths are the same as one by one, but the process must not be changed between them,
    and the sequence generator is ahead of the paths.
    """

    __slots__ = (
        "_antithetic_paths",
        "_brownian_bridge",
        "_current",
        "_generator",
        "_multi_path",
        "_n_assets",
        "_n_factors",
        "_paths",
        "_paths_at_once",
        "_process",
        "_sequences",
        "_time_grid",
    )

    def __init__(
        self,
        process: StochasticProcess,
        time_grid: TimeGrid,
        generator: GaussianSequenceGeneratorProtocol,
        brownian_bridge: bool = False,
    ) -> None:
        """Build a multi-D path generator.

        # C++ parity: ``MultiPathGenerator(process, times, gsg, bb=false)``
        # (multipathgenerator.hpp:72-88).
        """
        self._brownian_bridge: bool = brownian_bridge
        self._process: StochasticProcess = process
        self._generator: GaussianSequenceGeneratorProtocol = copy.deepcopy(generator)
        self._time_grid: TimeGrid = time_grid
        self._n_assets: int = process.size()
        self._n_factors: int = process.factors()
        qassert.require(
            generator.dimension() == self._n_factors * (len(time_grid) - 1),
            f"dimension ({generator.dimension()}) is not equal to "
            f"({self._n_factors} * {len(time_grid) - 1}) the number of "
            "factors times the number of time steps",
        )
        qassert.require(len(time_grid) > 1, "no times given")
        self._multi_path: MultiPath = MultiPath.from_assets_and_grid(
            self._n_assets, time_grid
        )
        # The sequences drawn for many paths, and the paths made of them by asset, path and time.
        self._paths_at_once: int = _FIRST_PATHS_AT_ONCE
        self._sequences: list[SequenceSample] = []
        self._current: int = -1
        self._paths: Array | None = None
        self._antithetic_paths: Array | None = None

    # --- path generation ---------------------------------------------------

    def next(self) -> MultiPathSample:
        return self._next(antithetic=False)

    def antithetic(self) -> MultiPathSample:
        return self._next(antithetic=True)

    def _next(self, *, antithetic: bool) -> MultiPathSample:
        # C++ parity: ``MultiPathGenerator::next(bool)`` (multipathgenerator.hpp:103-150).
        if self._brownian_bridge:
            # C++ parity: ``QL_FAIL("Brownian bridge not supported")``.
            raise LibraryException("Brownian bridge not supported")

        if self._process.evolves_many_paths() and _draws_many_sequences(self._generator):
            return self._next_of_many(self._generator, antithetic=antithetic)

        seq = (
            self._generator.last_sequence()
            if antithetic
            else self._generator.next_sequence()
        )

        m = self._n_assets
        n = self._n_factors
        path = self._multi_path

        increments = np.asarray(seq.value, dtype=np.float64)
        whole = self._process.evolve_path(self._time_grid, -increments if antithetic else increments)
        if whole is not None:
            for j in range(m):
                path[j].values[:] = whole[j]
            return MultiPathSample(value=path, weight=seq.weight)

        # Set initial values across all assets.
        asset: npt.NDArray[np.float64] = self._process.initial_values()
        for j in range(m):
            path[j].values[0] = float(asset[j])

        values = np.array(seq.value, dtype=np.float64)
        if antithetic:
            values = -values
        for i in range(1, path.path_size()):
            offset = (i - 1) * n
            t = self._time_grid[i - 1]
            dt = self._time_grid.dt(i - 1)
            increments = values[offset : offset + n]
            asset = self._process.evolve(t, asset, dt, increments)
            for j in range(m):
                path[j].values[i] = float(asset[j])
        return MultiPathSample(value=path, weight=seq.weight)

    def _next_of_many(
        self, generator: InverseCumulativeRsg[UniformSequenceGenerator], *, antithetic: bool
    ) -> MultiPathSample:
        if not self._sequences and antithetic:
            self._sequences = [generator.last_sequence()]
            self._current = 0
        elif not antithetic:
            self._current += 1
            if self._current >= len(self._sequences):
                self._sequences = generator.next_sequences(self._paths_at_once)
                self._paths_at_once = min(2 * self._paths_at_once, _PATHS_AT_ONCE)
                self._current = 0
                self._paths = None
                self._antithetic_paths = None
        if antithetic:
            if self._antithetic_paths is None:
                self._antithetic_paths = self._evolve_paths(-1.0)
            paths = self._antithetic_paths
        else:
            if self._paths is None:
                self._paths = self._evolve_paths(1.0)
            paths = self._paths
        for j in range(self._n_assets):
            self._multi_path[j].values[:] = paths[j, self._current]
        return MultiPathSample(value=self._multi_path, weight=self._sequences[self._current].weight)

    def _evolve_paths(self, sign: float) -> Array:
        # by time, factor and path
        steps = len(self._time_grid) - 1
        values = sign * np.array([sequence.value for sequence in self._sequences], dtype=np.float64)
        increments = values.T.reshape(steps, self._n_factors, len(self._sequences))
        result = np.empty((steps + 1, self._n_assets, len(self._sequences)))
        result[0] = self._process.initial_values()[:, np.newaxis]
        with np.errstate(all="ignore"):
            for i in range(steps):
                t, dt = self._time_grid[i], self._time_grid.dt(i)
                result[i + 1] = self._process.evolve_paths(t, result[i], dt, increments[i])
        return result.transpose(1, 2, 0).copy()


__all__ = ["MultiPathGenerator", "MultiPathSample"]
