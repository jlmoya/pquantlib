"""Exponential of a matrix.

# C++ parity: ql/math/matrixutilities/expm.{hpp,cpp}.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.matrix import Matrix
from pquantlib.math.ode.adaptive_runge_kutta import AdaptiveRungeKutta


def expm(m: Matrix, t: float = 1.0, tol: float = QL_EPSILON) -> Matrix:
    """``exp(t * m)``, the solution at ``t`` of ``x' = m * x`` for each column of the identity."""
    n = m.shape[0]
    qassert.require(n == m.shape[1], "Expm expects a square matrix")
    rows: list[list[float]] = m.tolist()

    def product(_: float, y: Sequence[float]) -> list[float]:
        result: list[float] = []
        for row in rows:
            element = 0.0
            for a, b in zip(row, y, strict=True):
                element += a * b
            result.append(element)
        return result

    runge_kutta = AdaptiveRungeKutta(tol)
    columns = [runge_kutta.solve(product, unit, 0.0, t) for unit in np.eye(n).tolist()]
    return np.array(columns, dtype=np.float64).T


__all__ = ["expm"]
