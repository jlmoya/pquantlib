"""Gaussian sequence generators driving Monte Carlo paths.

# C++ parity: ql/math/randomnumbers/inversecumulativersg.hpp +
# ql/math/randomnumbers/randomsequencegenerator.hpp +
# ql/math/randomnumbers/rngtraits.hpp (v1.42.1).

C++ composes Gaussian sequences via a template stack:

    RandomSequenceGenerator<URNG> →
        InverseCumulativeRsg<URsg, InverseCumulativeNormal> →
            rsg_type used by PathGenerator

i.e. each call to ``next_sequence`` draws ``dimension`` uniforms
from the underlying URNG, then maps each through
``InverseCumulativeNormal`` to get ``dimension`` independent
standard-normal variates plus a multiplicative weight.

The Python port collapses this stack into two cooperating classes:

* :class:`UniformRandomSequenceGenerator` — wraps a scalar uniform
  RNG (MT19937 typically) and emits length-``dimension`` ndarray
  samples per ``next_sequence`` call.
* :class:`InverseCumulativeNormalRsg` — wraps a uniform-sequence
  generator and applies
  :func:`pquantlib.math.distributions.inverse_cumulative_normal.InverseCumulativeNormal.standard_value`
  element-wise.

The factory :func:`make_pseudo_random_rsg(dimension, seed)` mirrors
C++ ``PseudoRandom::make_sequence_generator(dim, seed)`` — the only
combination needed for ``MCEuropeanEngine`` and friends in this
cluster.  Sobol-driven low-discrepancy generators reuse the same
``InverseCumulativeNormalRsg`` adapter (already validated in L5-A);
a low-discrepancy factory lands in a future cluster.

Both generators expose ``dimension()`` (so
:class:`PathGenerator` can validate ``dim == time_steps`` /
``factors * time_steps``), ``next_sequence()`` returning a
``SequenceSample`` of ``(values: ndarray[float64], weight: float)``,
and ``last_sequence()`` returning the most recent sample (used by
``PathGenerator.antithetic`` to fetch the previous draw and negate).
"""

from __future__ import annotations

import copy

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.random_number_generator import (
    RandomNumberGenerator,
    SequenceSample,
)

# ``SequenceSample`` is re-exported, not redefined. C++ has exactly one
# ``Sample<std::vector<Real>>`` (ql/methods/montecarlo/sample.hpp); this module
# used to declare a second, structurally identical dataclass, which made
# ``InverseCumulativeRsg`` (from ``math.randomnumbers``) fail to satisfy
# ``GaussianSequenceGeneratorProtocol`` nominally even though it satisfies it in
# every observable way. Engines that drive their generator through the
# ``PseudoRandom`` / ``LowDiscrepancy`` traits need the two to be the same type.


class UniformRandomSequenceGenerator:
    """Length-``dimension`` uniform sequence over a scalar URNG.

    # C++ parity: ``RandomSequenceGenerator<URNG>``
    # (randomsequencegenerator.hpp).
    """

    __slots__ = ("_dimension", "_last", "_urng", "_weight")

    def __init__(self, dimension: int, urng: RandomNumberGenerator) -> None:
        qassert.require(dimension > 0, "dimensionality must be greater than 0")
        self._set(dimension, copy.deepcopy(urng))

    @classmethod
    def from_seed(cls, dimension: int, seed: int = 0) -> UniformRandomSequenceGenerator:
        """A sequence of Mersenne Twister numbers. As in C++ the dimension is not checked."""
        result = cls.__new__(cls)
        result._set(dimension, MersenneTwisterUniformRng(seed))
        return result

    def _set(self, dimension: int, urng: RandomNumberGenerator) -> None:
        self._dimension: int = dimension
        self._urng: RandomNumberGenerator = urng
        self._last: npt.NDArray[np.float64] = np.zeros(dimension, dtype=np.float64)
        self._weight: float = 1.0

    def dimension(self) -> int:
        return self._dimension

    def next_sequence(self) -> SequenceSample:
        w = 1.0
        if isinstance(self._urng, MersenneTwisterUniformRng):
            out = self._urng.next_reals(self._dimension)
        else:
            out = np.empty(self._dimension, dtype=np.float64)
            for i in range(self._dimension):
                sample = self._urng.next()
                out[i] = sample.value
                w *= sample.weight
        self._last = out
        self._weight = w
        return SequenceSample(value=out, weight=w)

    def last_sequence(self) -> SequenceSample:
        return SequenceSample(value=self._last, weight=self._weight)


class InverseCumulativeNormalRsg:
    """Gaussian sequence generator over a uniform-sequence generator.

    # C++ parity: ``InverseCumulativeRsg<URsg, InverseCumulativeNormal>``
    # (inversecumulativersg.hpp).  Maps each uniform in the sequence
    # through the Acklam (Beasley-Springer) inverse-normal
    # approximation to obtain a unit-variance Gaussian variate.
    """

    __slots__ = ("_dimension", "_last", "_urs_gen", "_weight")

    def __init__(self, urs_gen: UniformRandomSequenceGenerator) -> None:
        self._urs_gen: UniformRandomSequenceGenerator = copy.deepcopy(urs_gen)
        self._dimension: int = urs_gen.dimension()
        self._last: npt.NDArray[np.float64] = np.zeros(self._dimension, dtype=np.float64)
        self._weight: float = 1.0

    def dimension(self) -> int:
        return self._dimension

    def next_sequence(self) -> SequenceSample:
        unif = self._urs_gen.next_sequence()
        gauss = InverseCumulativeNormal.standard_values(unif.value)
        self._last = gauss
        self._weight = unif.weight
        return SequenceSample(value=gauss, weight=unif.weight)

    def last_sequence(self) -> SequenceSample:
        return SequenceSample(value=self._last, weight=self._weight)


def make_pseudo_random_rsg(dimension: int, seed: int = 0) -> InverseCumulativeNormalRsg:
    """Factory mirroring C++ ``PseudoRandom::make_sequence_generator``.

    # C++ parity: ``GenericPseudoRandom<MT19937, InverseCumulativeNormal>
    #              ::make_sequence_generator(dim, seed)`` (rngtraits.hpp:51-57).

    Wires:
        Mersenne-Twister (seed) → UniformRandomSequenceGenerator(dim) →
        InverseCumulativeNormalRsg(dim) → caller-side PathGenerator.

    A seed of 0 takes the seed from the clock.
    """
    return InverseCumulativeNormalRsg(UniformRandomSequenceGenerator.from_seed(dimension, seed))


__all__ = [
    "InverseCumulativeNormalRsg",
    "SequenceSample",
    "UniformRandomSequenceGenerator",
    "make_pseudo_random_rsg",
]
