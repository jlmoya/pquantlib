"""SobolBrownianGenerator — Sobol Brownian generator + base + factory.

# C++ parity: ql/models/marketmodels/browniangenerators/
# sobolbrowniangenerator.{hpp,cpp} (v1.42.1).

Incremental Brownian generator using a Sobol low-discrepancy generator, the
inverse-cumulative Gaussian method, and Brownian bridging. The
``SobolBrownianGeneratorBase`` holds the ordering schema + bridge; the
``SobolBrownianGenerator`` concrete wraps a ``SobolRsg`` mapped through
``InverseCumulativeNormal``.

Three orderings assign the best-quality Sobol dimensions to factors / steps /
a diagonal schema (see ``Ordering``).

Divergences from C++:

- C++ bridges via ``boost::make_permutation_iterator`` over
  ``sample.value``; the Python port gathers the permuted slice into a plain
  list and calls the L5 ``BrownianBridge.transform`` (which uses unit-time
  steps, so its ``/sqrt(dt)`` normalization is the identity and the output
  matches the C++ unit-time bridge).

Divergence repaired (2026-08): the underlying stream used to be a
scipy-backed ``SobolRsg`` with Joe-Kuo direction numbers while C++ defaults to
Jaeckel, so for ``factors * steps > 2`` the generated paths differed from C++
and only the stream-independent parts (``ordered_indices``, ``transform``)
were cross-validated. ``SobolRsg`` is now a transcription of sobolrsg.cpp with
all ten direction-integer families, so the whole class is bit-exact, and
``Burley2020SobolBrownianGenerator`` — previously carved out — is here too.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Final

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.distributions.inverse_cumulative_normal import (
    InverseCumulativeNormal,
)
from pquantlib.math.randomnumbers.burley_2020_sobol_rsg import Burley2020SobolRsg
from pquantlib.math.randomnumbers.sobol_rsg import DirectionIntegers, SobolRsg
from pquantlib.methods.montecarlo.brownian_bridge import BrownianBridge
from pquantlib.models.marketmodels.brownian_generator import (
    BrownianGenerator,
    BrownianGeneratorFactory,
)

_PATHS_AT_ONCE: Final[int] = 128


def _fill_by_factor(m: list[list[int]], factors: int, steps: int) -> None:
    # C++ parity: sobolbrowniangenerator.cpp fillByFactor.
    counter = 0
    for i in range(factors):
        for j in range(steps):
            m[i][j] = counter
            counter += 1


def _fill_by_step(m: list[list[int]], factors: int, steps: int) -> None:
    # C++ parity: sobolbrowniangenerator.cpp fillByStep.
    counter = 0
    for j in range(steps):
        for i in range(factors):
            m[i][j] = counter
            counter += 1


def _fill_by_diagonal(m: list[list[int]], factors: int, steps: int) -> None:
    # C++ parity: sobolbrowniangenerator.cpp fillByDiagonal (variate 2 used
    # for the second factor's full path).
    i0 = 0
    j0 = 0
    i = 0
    j = 0
    counter = 0
    while counter < factors * steps:
        m[i][j] = counter
        counter += 1
        if i == 0 or j == steps - 1:
            # completed a diagonal; start a new one
            if i0 < factors - 1:
                i0 += 1
                j0 = 0
            else:
                i0 = factors - 1
                j0 += 1
            i = i0
            j = j0
        else:
            i -= 1
            j += 1


class SobolBrownianGeneratorBase(BrownianGenerator):
    """Base Sobol Brownian generator (ordering + bridge, abstract stream).

    # C++ parity: sobolbrowniangenerator.hpp SobolBrownianGeneratorBase.

    Subclasses provide the Sobol (already-Gaussian) samples via
    ``_next_sequences``.
    """

    class Ordering(IntEnum):
        """Sobol-dimension-to-(factor, step) assignment schema.

        # C++ parity: sobolbrowniangenerator.hpp
        # SobolBrownianGeneratorBase::Ordering.
        """

        FACTORS = 0  #: best-quality variates drive the first factor's path
        STEPS = 1  #: best-quality variates drive the largest steps
        DIAGONAL = 2  #: diagonal schema mixing factors + steps

    def __init__(self, factors: int, steps: int, ordering: Ordering) -> None:
        self._factors = factors
        self._steps = steps
        self._ordering = ordering
        self._bridge = BrownianBridge(steps)
        self._last_step = 0
        self._ordered_indices: list[list[int]] = [
            [0] * steps for _ in range(factors)
        ]
        # The variates of the current path, first by step and then by factor, and the paths to come.
        self._path: list[list[float]] = [[0.0] * factors for _ in range(steps)]
        self._paths: list[list[list[float]]] = []

        if ordering == self.Ordering.FACTORS:
            _fill_by_factor(self._ordered_indices, factors, steps)
        elif ordering == self.Ordering.STEPS:
            _fill_by_step(self._ordered_indices, factors, steps)
        elif ordering == self.Ordering.DIAGONAL:
            _fill_by_diagonal(self._ordered_indices, factors, steps)
        else:  # pragma: no cover - defensive
            qassert.fail("unknown ordering")

    def _next_sequences(self, count: int) -> Array:
        """The next ``count`` Sobol samples of ``factors*steps`` normal variates, one in each row.

        # C++ parity: SobolBrownianGeneratorBase::nextSequence (pure virtual),
        # which gives one sample.
        """
        raise NotImplementedError

    def next_path(self) -> float:
        """Draw a new bridged path; return weight 1.0.

        # C++ parity: sobolbrowniangenerator.cpp
        # SobolBrownianGeneratorBase::nextPath.

        The paths are made ``_PATHS_AT_ONCE`` at a time.
        """
        if not self._paths:
            samples = self._next_sequences(_PATHS_AT_ONCE)
            # Axes: path, factor, step; the bridge wants the step first.
            permuted = samples[:, np.array(self._ordered_indices)]
            bridged = self._bridge.transform_columns(permuted.transpose(2, 0, 1))
            self._paths = bridged.transpose(1, 0, 2).tolist()
            self._paths.reverse()
        self._path = self._paths.pop()
        self._last_step = 0
        return 1.0

    def next_step(self, output: list[float]) -> float:
        """Fill ``output`` with the bridged variates for the current step.

        # C++ parity: sobolbrowniangenerator.cpp
        # SobolBrownianGeneratorBase::nextStep.
        """
        output[: self._factors] = self._path[self._last_step]
        self._last_step += 1
        return 1.0

    def next_whole_path(self) -> list[list[float]]:
        """``next_path`` and all its ``next_step`` at once: the variates by step and factor. Not in C++."""
        self.next_path()
        self._last_step = self._steps
        return self._path

    def number_of_factors(self) -> int:
        return self._factors

    def number_of_steps(self) -> int:
        return self._steps

    def paths_in_advance(self) -> int:
        return _PATHS_AT_ONCE

    # -- test interface (C++ parity) --------------------------------------

    def ordered_indices(self) -> list[list[int]]:
        """The factor x step Sobol-dimension assignment schema.

        # C++ parity: SobolBrownianGeneratorBase::orderedIndices.
        """
        return self._ordered_indices

    def transform(self, variates: list[list[float]]) -> list[list[float]]:
        """Brownian-bridge a ``factors*steps`` x ``nPaths`` variate block.

        # C++ parity: sobolbrowniangenerator.cpp
        # SobolBrownianGeneratorBase::transform.

        ``variates[k][path]`` (``k`` in ``[0, factors*steps)``); returns
        ``retVal[factor][path*steps + step]``.
        """
        dim = self._factors * self._steps
        qassert.require(len(variates) == dim, "inconsistent variate vector")
        n_paths = len(variates[0])
        ret_val: list[list[float]] = [
            [0.0] * (n_paths * self._steps) for _ in range(self._factors)
        ]
        for j in range(n_paths):
            sample = [variates[k][j] for k in range(dim)]
            for i in range(self._factors):
                permuted = np.array(
                    [sample[self._ordered_indices[i][s]] for s in range(self._steps)],
                    dtype=np.float64,
                )
                bridged = self._bridge.transform(permuted)
                base = j * self._steps
                for s in range(self._steps):
                    ret_val[i][base + s] = float(bridged[s])
        return ret_val


class SobolBrownianGenerator(SobolBrownianGeneratorBase):
    """Sobol Brownian generator (Sobol stream through inverse-cumulative normal).

    # C++ parity: sobolbrowniangenerator.hpp SobolBrownianGenerator.
    """

    Ordering = SobolBrownianGeneratorBase.Ordering

    def __init__(
        self,
        factors: int,
        steps: int,
        ordering: SobolBrownianGeneratorBase.Ordering,
        seed: int = 0,
        direction_integers: DirectionIntegers = DirectionIntegers.Jaeckel,
    ) -> None:
        super().__init__(factors, steps, ordering)
        # C++ parity: InverseCumulativeRsg<SobolRsg, InverseCumulativeNormal>
        # (SobolRsg(factors*steps, seed, integers), InverseCumulativeNormal()).
        self._sobol = SobolRsg(factors * steps, seed, direction_integers)

    def _next_sequences(self, count: int) -> Array:
        return InverseCumulativeNormal.standard_values(self._sobol.next_sequences(count))


class SobolBrownianGeneratorFactory(BrownianGeneratorFactory):
    """Factory building ``SobolBrownianGenerator`` instances.

    # C++ parity: sobolbrowniangenerator.hpp SobolBrownianGeneratorFactory.
    """

    def __init__(
        self,
        ordering: SobolBrownianGeneratorBase.Ordering,
        seed: int = 0,
        direction_integers: DirectionIntegers = DirectionIntegers.Jaeckel,
    ) -> None:
        self._ordering = ordering
        self._seed = seed
        self._direction_integers = direction_integers

    def create(self, factors: int, steps: int) -> BrownianGenerator:
        return SobolBrownianGenerator(
            factors, steps, self._ordering, self._seed, self._direction_integers
        )


class Burley2020SobolBrownianGenerator(SobolBrownianGeneratorBase):
    """Brownian generator over an Owen-scrambled (Burley 2020) Sobol stream.

    # C++ parity: sobolbrowniangenerator.hpp Burley2020SobolBrownianGenerator.
    """

    Ordering = SobolBrownianGeneratorBase.Ordering

    def __init__(
        self,
        factors: int,
        steps: int,
        ordering: SobolBrownianGeneratorBase.Ordering,
        seed: int = 42,
        direction_integers: DirectionIntegers = DirectionIntegers.Jaeckel,
        scramble_seed: int = 43,
    ) -> None:
        super().__init__(factors, steps, ordering)
        # C++ parity: InverseCumulativeRsg<Burley2020SobolRsg,
        # InverseCumulativeNormal>(Burley2020SobolRsg(factors*steps, seed,
        # integers, scrambleSeed), InverseCumulativeNormal()).
        self._sobol = Burley2020SobolRsg(
            factors * steps, seed, direction_integers, scramble_seed
        )

    def _next_sequences(self, count: int) -> Array:
        uniforms = np.array([self._sobol.next_sequence() for _ in range(count)], dtype=np.float64)
        return InverseCumulativeNormal.standard_values(uniforms)


class Burley2020SobolBrownianGeneratorFactory(BrownianGeneratorFactory):
    """Factory building ``Burley2020SobolBrownianGenerator`` instances.

    # C++ parity: sobolbrowniangenerator.hpp
    # Burley2020SobolBrownianGeneratorFactory.
    """

    def __init__(
        self,
        ordering: SobolBrownianGeneratorBase.Ordering,
        seed: int = 42,
        direction_integers: DirectionIntegers = DirectionIntegers.Jaeckel,
        scramble_seed: int = 43,
    ) -> None:
        self._ordering = ordering
        self._seed = seed
        self._direction_integers = direction_integers
        self._scramble_seed = scramble_seed

    def create(self, factors: int, steps: int) -> BrownianGenerator:
        return Burley2020SobolBrownianGenerator(
            factors,
            steps,
            self._ordering,
            self._seed,
            self._direction_integers,
            self._scramble_seed,
        )
