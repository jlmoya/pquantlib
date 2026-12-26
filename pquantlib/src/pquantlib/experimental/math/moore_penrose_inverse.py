"""moore_penrose_inverse — Moore-Penrose pseudo-inverse of a real matrix.

# C++ parity: ql/experimental/math/moorepenroseinverse.hpp @ v1.44.1.

``V * diag(1 / sigma_i) * U^T`` from the port's own :class:`~pquantlib.math.matrixutilities.svd.SVD`. The inverse of a
singular value is zero if the value is not above the tolerance, by default ``max(m, n) * eps * sigma_max``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.matrix import matrix_product
from pquantlib.math.matrixutilities.svd import SVD


def moore_penrose_inverse(matrix: npt.ArrayLike, tol: float | None = None) -> npt.NDArray[np.float64]:
    """Moore-Penrose pseudo-inverse of a real matrix.

    :param matrix: the (m x n) real matrix. As in C++ it cannot have more columns than rows.
    :param tol: optional absolute singular-value cut-off.
    :returns: the (n x m) pseudo-inverse.
    """
    a = np.asarray(matrix, dtype=np.float64)
    m, n = a.shape
    svd = SVD(a)
    sigma = svd.singular_values()
    tol0 = max(m, n) * QL_EPSILON * abs(float(sigma[0])) if tol is None else tol
    inverses = np.zeros((n, n), dtype=np.float64)
    for i in range(min(m, n)):
        if abs(float(sigma[i])) > tol0:
            inverses[i, i] = 1.0 / float(sigma[i])
    return matrix_product(matrix_product(svd.v(), inverses), svd.u().T)
