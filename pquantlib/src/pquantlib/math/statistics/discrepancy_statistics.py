"""Sequence statistics with an L2 discrepancy calculation.

# C++ parity: ql/math/statistics/discrepancystatistics.hpp +
#             ql/math/statistics/discrepancystatistics.cpp.

The discrepancy is *not* recomputed from the point set on demand: ``add``
folds each new point into two running sums (``adiscr_``, ``cdiscr_``) and
``discrepancy()`` only assembles them. A batch recomputation would agree on
the final value and disagree on every intermediate one — and intermediate
values are exactly what the low-discrepancy test-suite reads, sampling the
discrepancy as the sequence grows. The incremental update below is
therefore transcribed literally, including the two separate inner loops
that differ only in which argument of ``max`` is the new point.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.statistics.sequence_statistics import SequenceStatistics


class DiscrepancyStatistics(SequenceStatistics):
    """Sequence statistics plus the L2 discrepancy of the point set.

    # C++ parity: ``class DiscrepancyStatistics``
    # (discrepancystatistics.hpp:35-98).
    """

    _adiscr: float
    _bdiscr: float
    _cdiscr: float
    _ddiscr: float
    _table: Array

    def __init__(self, dimension: int) -> None:
        """Build over ``dimension``-dimensional points.

        # C++ parity: discrepancystatistics.hpp:103-106 — the base
        # constructor already resets, and the body resets again.
        """
        super().__init__(dimension)
        self.reset(dimension)

    def reset(self, dimension: int = 0) -> None:
        """(Re-)initialize; ``dimension=0`` keeps the current one.

        # C++ parity: discrepancystatistics.hpp:108-120.
        """
        if dimension == 0:  # if no size given,
            dimension = self._dimension  # keep the current one
        qassert.require(dimension != 1, "dimension==1 not allowed")

        super().reset(dimension)

        self._table = np.zeros((dimension, 64))
        self._tabulated: list[list[tuple[float, float]]] = [s.data() for s in self._stats]
        self._adiscr = 0.0
        self._bdiscr = 1.0 / ieee.power(2.0, dimension - 1)
        self._cdiscr = 0.0
        self._ddiscr = 1.0 / ieee.power(3.0, dimension)

    def add(self, sample: Sequence[float], weight: float = 1.0) -> None:
        """Add a point and fold it into the running discrepancy sums.

        # C++ parity: discrepancystatistics.hpp:49-93.
        """
        super().add(sample, weight)

        n = self.samples()
        x = np.array(sample, dtype=np.float64)
        self._cdiscr += float(np.multiply.reduce(1.0 - x * x))

        # C++ has two loops, which differ in the order of the two points only
        others = self._components(n - 1)
        products = np.multiply.reduce(1.0 - np.maximum(others, x[:, np.newaxis]), axis=0)
        terms = np.concatenate(([self._adiscr], np.repeat(products, 2), [np.multiply.reduce(1.0 - x)]))
        self._adiscr = float(np.add.accumulate(terms)[-1])
        self._table[:, n - 1] = x

    def _components(self, count: int) -> Array:
        """The first ``count`` samples as columns, in the order in which each component has them.

        A percentile sorts the samples of a component for itself.
        """
        data = [s.data() for s in self._stats]
        if self._table.shape[1] <= count:
            self._table = np.concatenate((self._table, np.zeros((self._dimension, count + 64))), axis=1)
        for row, component in enumerate(data):
            if component is not self._tabulated[row]:
                self._table[row, :count] = [value for value, _ in component[:count]]
        self._tabulated = data
        return self._table[:, :count]

    def discrepancy(self) -> float:
        """The L2 discrepancy of the accumulated point set.

        # C++ parity: discrepancystatistics.cpp:24-52.
        """
        n = self.samples()
        return ieee.sqrt(
            ieee.divide(self._adiscr, n * n) - ieee.divide(self._bdiscr, n) * self._cdiscr + self._ddiscr
        )
