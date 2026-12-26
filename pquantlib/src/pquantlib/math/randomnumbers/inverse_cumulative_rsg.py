"""Inverse-cumulative random *sequence* generator.

# C++ parity: ql/math/randomnumbers/inversecumulativersg.hpp —
# ``template <class USG, class IC> class InverseCumulativeRsg``.

Maps every coordinate of a uniform sequence through an inverse cumulative
distribution, carrying the sequence's weight across unchanged. This is the
class that turns ``SobolRsg`` into the Gaussian sequence generator behind
``LowDiscrepancy`` and ``SobolBrownianGenerator``.
"""

from __future__ import annotations

import copy
from typing import Final

import numpy as np

from pquantlib.math.array import Array
from pquantlib.math.distributions.inverse_cumulative_normal import (
    InverseCumulativeNormal,
)
from pquantlib.math.randomnumbers.random_number_generator import (
    InverseCumulative,
    SequenceSample,
    UniformSequenceGenerator,
    sequence_parts,
)
from pquantlib.math.randomnumbers.random_sequence_generator import RandomSequenceGenerator
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg

# Up to this many numbers are faster one by one than as an array.
_FEW: Final[int] = 20


class InverseCumulativeRsg[
    Usg: UniformSequenceGenerator, Ic: InverseCumulative = InverseCumulativeNormal
]:
    """Uniform sequences mapped through an inverse cumulative distribution.

    # C++ parity: ``InverseCumulativeRsg<USG, IC>``
    # (inversecumulativersg.hpp:60-73).

    Both C++ constructors collapse into one optional argument: omit
    ``inverse_cumulative`` and you get ``InverseCumulativeNormal()``, which is
    what C++'s default-constructed ``IC ICD_;`` member gives.
    """

    __slots__ = ("_dimension", "_icd", "_usg", "_x", "_x_weight")

    def __init__(
        self,
        uniform_sequence_generator: Usg,
        inverse_cumulative: Ic | None = None,
    ) -> None:
        # C++ parity: QuantLib v1.44.1 inversecumulativersg.hpp:67-81.
        self._usg: Usg = copy.deepcopy(uniform_sequence_generator)
        self._dimension: int = uniform_sequence_generator.dimension()
        self._x: Array = np.zeros(self._dimension, dtype=np.float64)
        self._x_weight: float = 1.0
        if inverse_cumulative is None:
            self._icd: InverseCumulative = InverseCumulativeNormal()
        elif type(inverse_cumulative) is InverseCumulativeNormal:
            # The frozen normal contains only two floats. Subclasses may have mutable state.
            self._icd = inverse_cumulative
        else:
            self._icd = copy.deepcopy(inverse_cumulative)

    def next_sequence(self) -> SequenceSample:
        """Next sequence, coordinate-wise through the inverse cumulative.

        # C++ parity: ``nextSequence`` (inversecumulativersg.hpp:85-97).
        """
        values, weight = sequence_parts(self._usg.next_sequence())
        self._x = self._mapped(values)
        self._x_weight = weight
        return SequenceSample(value=self._x.copy(), weight=weight)

    def next_sequences(self, count: int) -> list[SequenceSample]:
        """What ``count`` calls of ``next_sequence`` return."""
        if count == 0:
            return []
        if type(self) is not InverseCumulativeRsg:
            return [self.next_sequence() for _ in range(count)]
        usg = self._usg
        # QuantLib v1.44.1 inversecumulativersg.hpp:85-90 takes the weight from each scalar draw.
        if type(usg) is SobolRsg:
            uniforms = usg.next_sequences(count)
            weights = [1.0] * count
        elif isinstance(usg, RandomSequenceGenerator):
            samples = usg.next_sequences(count)
            uniforms = np.array([sample.value for sample in samples], dtype=np.float64)
            weights = [sample.weight for sample in samples]
        else:
            return [self.next_sequence() for _ in range(count)]
        values = self._mapped(uniforms)
        self._x = values[-1].copy()
        self._x_weight = weights[-1]
        return [SequenceSample(value=x, weight=w) for x, w in zip(values, weights, strict=True)]

    def _mapped(self, uniforms: Array) -> Array:
        icd = self._icd
        # Subclasses can override the scalar quantile called by QuantLib v1.44.1 inversecumulativersg.hpp:90.
        if uniforms.size > _FEW and type(icd) is InverseCumulativeNormal:
            return icd.average + icd.sigma * InverseCumulativeNormal.standard_values(uniforms)
        values = [icd(u) for u in uniforms.ravel().tolist()]
        return np.array(values, dtype=np.float64).reshape(uniforms.shape)

    def last_sequence(self) -> SequenceSample:
        """Most recent mapped sequence.

        # C++ parity: ``lastSequence`` (inversecumulativersg.hpp:66).
        """
        return SequenceSample(value=self._x.copy(), weight=self._x_weight)

    def dimension(self) -> int:
        """Output vector dimension.

        # C++ parity: ``dimension`` (inversecumulativersg.hpp:67).
        """
        return self._dimension


__all__ = ["InverseCumulativeRsg"]
