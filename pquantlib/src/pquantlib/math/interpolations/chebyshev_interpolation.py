"""Lagrange interpolation at Chebyshev nodes.

# C++ parity: ql/math/interpolations/chebyshevinterpolation.{hpp,cpp}.

The nodes are on ``[-1, 1]``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from enum import IntEnum

import numpy as np

from pquantlib import qassert
from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.math.ieee import divide
from pquantlib.math.interpolations.lagrange_interpolation import LagrangeInterpolation


class PointsType(IntEnum):
    """Families of Chebyshev nodes.

    # C++ parity: ``ChebyshevInterpolation::PointsType``.
    """

    FirstKind = 0
    """Inner points only."""
    SecondKind = 1
    """The ends of the range are nodes."""


def chebyshev_nodes_canonical(n: int, points_type: PointsType) -> Array:
    """The ``n`` nodes on ``[-1, 1]``.

    # C++ parity: the static ``ChebyshevInterpolation::nodes``.
    """
    i = np.arange(n, dtype=np.float64)
    if points_type == PointsType.FirstKind:
        return -elementwise.cos((i + 0.5) * math.pi / n)
    return -elementwise.cos(np.array([divide(x, n - 1.0) for x in (i * math.pi).tolist()], dtype=np.float64))


class ChebyshevInterpolation(LagrangeInterpolation):
    """Lagrange interpolation of a function or of values at the Chebyshev nodes.

    # C++ parity: ``class ChebyshevInterpolation``.

    Args:
        n, f: number of nodes and function to interpolate.
        points_type: family of nodes.
        values: values at the nodes, instead of ``n`` and ``f``.
    """

    def __init__(
        self,
        n: int | None = None,
        f: Callable[[float], float] | None = None,
        points_type: PointsType = PointsType.SecondKind,
        values: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        if values is not None:
            qassert.require(n is None and f is None, "either 'values' or 'n' and 'f'")
            xs = chebyshev_nodes_canonical(len(values), points_type)
            ys = np.array(values, dtype=np.float64)
        else:
            if n is None or f is None:
                qassert.fail("either 'values' or 'n' and 'f'")
            xs = chebyshev_nodes_canonical(n, points_type)
            ys = np.array([f(x) for x in xs.tolist()], dtype=np.float64)
        super().__init__(xs, ys)

    def update_y(self, y_values: Sequence[float] | np.ndarray) -> None:
        """Take a copy of other values at the nodes.

        # C++ parity: ``ChebyshevInterpolation::updateY``.
        """
        qassert.require(len(y_values) == self._ys.shape[0], "interpolation override has the wrong length")
        self._ys = np.array(y_values, dtype=np.float64)

    def nodes(self) -> Array:
        """# C++ parity: ``ChebyshevInterpolation::nodes``."""
        return self._xs.copy()


__all__ = ["ChebyshevInterpolation", "PointsType", "chebyshev_nodes_canonical"]
