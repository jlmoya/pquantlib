"""Product of a sparse matrix and an array.

# C++ parity: ``prod`` in ql/math/matrixutilities/sparsematrix.hpp.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from pquantlib import qassert
from pquantlib.math.array import Array


def prod(a: csr_matrix, x: Array) -> Array:
    """``a * x``, with every row added up from left to right as C++ does.

    scipy's own product may fuse multiplications and additions, depending on how it was compiled, and
    then gives other last digits on other machines.
    """
    matrix = cast("Any", a)
    rows_of_a, columns_of_a = matrix.shape
    qassert.require(
        x.size == columns_of_a,
        f"vectors and sparse matrices with different sizes ({x.size}, {rows_of_a}x{columns_of_a}) cannot be multiplied",
    )
    matrix.sort_indices()
    row_starts: npt.NDArray[np.int64] = matrix.indptr
    columns: npt.NDArray[np.int64] = matrix.indices
    values: Array = matrix.data
    begin, end = row_starts[:-1], row_starts[1:]
    terms = values * x[columns]
    # C++ gives the result the size of ``x``.
    result = np.zeros(max(rows_of_a, columns_of_a), dtype=np.float64)
    for j in range(int(np.max(end - begin, initial=0))):
        rows = np.flatnonzero(begin + j < end)
        result[rows] += terms[begin[rows] + j]
    return result


__all__ = ["prod"]
