"""QR decomposition and least-squares solution by the routines of MINPACK.

# C++ parity: ql/math/matrixutilities/qrdecomposition.{hpp,cpp} (v1.43).

The Householder vectors and the pivoting are those of ``qrfac`` in
``math/optimization/lmdif``. LAPACK chooses other pivots and other signs.
"""

from __future__ import annotations

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.optimization.lmdif import qrfac, qrsolv


def qr_decomposition(m: Matrix, pivot: bool = True) -> tuple[list[int], Matrix, Matrix]:
    """Return ``(ipvt, q, r)`` such that column ``j`` of ``q @ r`` is column ``ipvt[j]`` of ``m``.

    # C++ parity: ``qrDecomposition``, which returns ``q`` and ``r`` through
    # its arguments. ``q`` has the shape of ``m`` and ``r`` is square.
    """
    a: Matrix = np.array(m, dtype=np.float64)
    rows, columns = a.shape
    ipvt, rdiag, _ = qrfac(a, pivot)
    r: Matrix = np.zeros((columns, columns))
    size = min(rows, columns)
    r[:size] = np.triu(a[:size], 1)
    np.fill_diagonal(r, rdiag)

    q: Matrix = np.zeros((rows, columns))
    if rows > columns:
        np.fill_diagonal(q, 1.0)
        for i in reversed(range(size)):
            if abs(a[i, i]) > QL_EPSILON:
                v = a[i:, i]
                w = matrix_product(q[i:].T, v)
                q[i:] -= np.multiply.outer((1.0 / a[i, i]) * v, w)
    else:
        w = np.eye(rows)
        for j in range(size):
            if a[j, j] != 0.0:
                v = a[j:, j]
                w[:, j:] -= np.multiply.outer(matrix_product(w[:, j:], v) / a[j, j], v)
            q[:, j] = w[:, j]
    return ipvt, q, r


def qr_solve(a: Matrix, b: Array, pivot: bool = True, d: Array | None = None) -> Array:
    """Solve ``a @ x = b`` and ``d * x = 0`` in the least-squares sense.

    # C++ parity: ``qrSolve``. A missing or empty ``d`` stands for zeros.
    """
    rows, columns = a.shape
    diagonal: list[float] = [] if d is None else d.tolist()
    qassert.require(b.size == rows, "dimensions of A and b don't match")
    qassert.require(len(diagonal) in (0, columns), "dimensions of A and d don't match")
    ipvt, q, r = qr_decomposition(a, pivot)
    x, _ = qrsolv(r.T.tolist(), ipvt, diagonal or [0.0] * columns, matrix_product(q.T, b).tolist())
    return np.array(x)


__all__ = ["qr_decomposition", "qr_solve"]
