"""Matrix — rank-2 dense float64 matrix type alias.

# C++ parity: ql/math/matrix.hpp (v1.42.1) — ``QuantLib::Matrix``.

C++ wraps ``boost::numeric::ublas::matrix<Real>`` in a thin ``Matrix``
class. JQuantLib reimplemented this as a custom ``Matrix`` class
because the JVM lacked vectorized primitive 2-D arrays (and a
``double[][]`` jagged array is the wrong shape for BLAS-style ops).

PQuantLib diverges: ``Matrix`` is a **type alias** for
``numpy.typing.NDArray[numpy.float64]``. Same rationale as ``Array``:

- numpy gives us element by element operations without a wrapper. Products,
  inverses and decompositions that C++ computes itself have functions of
  their own, because BLAS and LAPACK round differently.
- Pyright sees a rank-agnostic ``NDArray[float64]``; the rank-2
  invariant is documented and enforced at runtime via ``matrix.ndim == 2``.
- Indexing is C-order ``m[row, col]`` matching C++ ``m[i][j]`` with
  ``i`` the row index. Bilinear interpolation uses ``z[j, i]`` (j=y, i=x)
  as in the C++ source.

Construction helpers (when needed) should use ``numpy.asarray(..., dtype=float64)``
with explicit 2-D nesting at the call site, or ``numpy.zeros((rows, cols),
dtype=float64)`` / ``numpy.eye(n, dtype=float64)``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math.array import Array

# RANK INVARIANT: 2-D. Pyright cannot enforce this at the type level
# (NDArray has no rank parameter in current numpy stubs); callers MUST
# treat ``Matrix`` as a rank-2 ``float64`` matrix indexed as
# ``m[row, col]``. Use ``Array`` for rank-1.
type Matrix = npt.NDArray[np.float64]


def matrix_product(m1: Matrix, m2: Matrix | Array) -> Matrix:
    """C++ ``operator*`` of a matrix with a matrix or an array.

    C++ adds the products from the first to the last. ``m1 @ m2`` calls BLAS,
    which adds in another order and so rounds differently.
    """
    rows, columns = m1.shape
    if m2.ndim == 1:
        qassert.require(
            m2.shape[0] == columns,
            f"vectors and matrices with different sizes ({m2.shape[0]}, {rows}x{columns}) cannot be multiplied",
        )
        if columns > 0:
            with np.errstate(all="ignore"):
                # + 0.0 since C++ starts from there: no sum is -0.0
                return np.add.accumulate(m1 * m2, axis=1)[:, -1] + 0.0
    else:
        qassert.require(
            m2.shape[0] == columns,
            f"matrices with different sizes ({rows}x{columns}, {m2.shape[0]}x{m2.shape[1]}) cannot be multiplied",
        )
    result: Matrix = np.zeros((rows, *m2.shape[1:]))
    with np.errstate(all="ignore"):
        for k in range(columns):
            result += np.multiply.outer(m1[:, k], m2[k])
    return result


def inverse(m: Matrix) -> Matrix:
    """C++ ``inverse``, which raises if the matrix is singular."""
    a, pivots, singular = _lu_factorize(m)
    qassert.require(not singular, "singular matrix given")
    size = a.shape[0]
    result: Matrix = np.eye(size)
    for i, pivot in enumerate(pivots):
        _swap_rows(result, i, pivot)
    for n in range(size):
        result[n + 1 :] -= np.multiply.outer(a[n + 1 :, n], result[n])
    for n in reversed(range(size)):
        result[n] /= a[n, n]
        result[:n] -= np.multiply.outer(a[:n, n], result[n])
    return result


def determinant(m: Matrix) -> float:
    """C++ ``determinant``."""
    a, pivots, _ = _lu_factorize(m)
    result = 1.0
    for i, pivot in enumerate(pivots):
        result *= -float(a[i, i]) if pivot != i else float(a[i, i])
    return result


def _lu_factorize(m: Matrix) -> tuple[Matrix, list[int], bool]:
    """LU factors with partial pivoting, the row swapped with each row, and whether a pivot is zero.

    # C++ parity: boost::numeric::ublas::lu_factorize, with its order of
    # operations: it multiplies by the reciprocal of the pivot.
    """
    qassert.require(m.shape[0] == m.shape[1], "matrix is not square")
    a: Matrix = np.array(m, dtype=np.float64)
    pivots: list[int] = []
    singular = False
    for i in range(a.shape[0]):
        # like ublas, passing over a NaN
        pivot = i + int(np.argmax(np.nan_to_num(np.abs(a[i:, i]), nan=-1.0, posinf=np.inf)))
        if a[pivot, i] != 0.0:
            _swap_rows(a, i, pivot)
            a[i + 1 :, i] *= 1.0 / float(a[i, i])
        else:
            pivot = i
            singular = True
        pivots.append(pivot)
        a[i + 1 :, i + 1 :] -= np.multiply.outer(a[i + 1 :, i], a[i, i + 1 :])
    return a, pivots, singular


def _swap_rows(m: Matrix, i: int, j: int) -> None:
    if i != j:
        m[[i, j]] = m[[j, i]]
