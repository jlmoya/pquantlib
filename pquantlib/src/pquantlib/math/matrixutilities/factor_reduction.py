"""Reduction of a correlation matrix to one factor.

# C++ parity: ql/math/matrixutilities/factorreduction.{hpp,cpp}.
"""

from __future__ import annotations

import numpy as np

from pquantlib import qassert
from pquantlib.math.ieee import divide, sqrt
from pquantlib.math.matrix import Matrix
from pquantlib.math.matrixutilities.symmetric_schur_decomposition import SymmetricSchurDecomposition

_TOLERANCE = 1.0e-6


def factor_reduction(matrix: Matrix, max_iterations: int = 25) -> list[float]:
    """Correlation of each variable with the one factor that all share.

    # C++ parity: ``factorReduction``. The row of the matrix, and not the
    # eigenvector, gives the next correlations.
    """
    qassert.require(matrix.shape[0] == matrix.shape[1], "Input matrix is not square")
    m = np.array(matrix, dtype=np.float64)
    n = m.shape[0]
    correlations: list[float] = []
    for column in m.T.tolist():
        squares = 0.0
        for element in column:
            squares += element * element
        correlations.append(sqrt(divide(squares - 1.0, n - 1.0)))

    iteration = 0
    while True:
        np.fill_diagonal(m, correlations)
        eigenvalues = SymmetricSchurDecomposition(m).eigenvalues()
        largest = 0
        for i in range(1, n):
            if eigenvalues[largest] < eigenvalues[i]:
                largest = i
        row: list[float] = m[largest].tolist()
        distance = -1.0
        for i, (new, old) in enumerate(zip(row, correlations, strict=True)):
            difference = divide(abs(new - old), old)
            if i == 0 or distance < difference:
                distance = difference
        correlations = row
        if not distance > _TOLERANCE:
            break
        iteration += 1
        if iteration > max_iterations:
            break
    qassert.require(iteration < max_iterations, f"convergence not reached after {iteration} iterations")
    return correlations


__all__ = ["factor_reduction"]
