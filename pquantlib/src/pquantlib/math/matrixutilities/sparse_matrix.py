"""Product of a sparse matrix and an array.

# C++ parity: ``prod`` in ql/math/matrixutilities/sparsematrix.hpp.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from pquantlib.math.array import Array


def prod(a: csr_matrix, x: Array) -> Array:
    """``a * x``, with every row added up from left to right as C++ does.

    scipy's own product may fuse multiplications and additions, depending on how it was compiled, and
    then gives other last digits on other machines.
    """
    matrix = cast("Any", a)
    matrix.sort_indices()
    row_starts: npt.NDArray[np.int64] = matrix.indptr
    columns: npt.NDArray[np.int64] = matrix.indices
    values: Array = matrix.data
    begin, end = row_starts[:-1], row_starts[1:]
    terms = values * x[columns]
    result = np.zeros(begin.size, dtype=np.float64)
    for j in range(int(np.max(end - begin, initial=0))):
        rows = np.flatnonzero(begin + j < end)
        result[rows] += terms[begin[rows] + j]
    return result


__all__ = ["prod"]
