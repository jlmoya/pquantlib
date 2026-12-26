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
    row_lengths: npt.NDArray[np.int64] = row_starts[1:] - row_starts[:-1]
    row_of_term = np.repeat(np.arange(int(rows_of_a), dtype=np.int64), row_lengths)
    # ``bincount`` adds the terms one after the other. C++ gives the result the size of ``x``.
    result = np.bincount(
        row_of_term, weights=values * x[columns], minlength=int(max(rows_of_a, columns_of_a))
    )
    return result.astype(np.float64)


__all__ = ["prod"]
