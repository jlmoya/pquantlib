"""Pseudo square roots of a real symmetric matrix, with salvaging algorithms.

# C++ parity: ql/math/matrixutilities/pseudosqrt.{hpp,cpp} (v1.43).

The root ``B`` of ``M`` satisfies ``B @ B.T == M``. A matrix with negative
eigenvalues has none; the salvaging algorithm then says what to do instead.
The signs of ``B`` matter to those who multiply it by random numbers, so the
eigenvectors come from the C++ algorithm and not from LAPACK.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Final

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array, dot_product
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.matrixutilities.cholesky import cholesky_decomposition
from pquantlib.math.matrixutilities.symmetric_schur_decomposition import SymmetricSchurDecomposition
from pquantlib.math.optimization.conjugate_gradient import ConjugateGradient
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.problem import Problem

_HIGHAM_ITERATIONS: Final = 40
_HIGHAM_TOLERANCE: Final = 1.0e-6
# largest and smallest cosine from which an angle is taken
_COSINE_LIMIT: Final = 1.0 - 1.0e-16


class SalvagingAlgorithm(Enum):
    """What to do with negative eigenvalues.

    # C++ parity: ``SalvagingAlgorithm::Type`` (pseudosqrt.hpp).
    """

    NONE = "None"
    SPECTRAL = "Spectral"
    HYPERSPHERE = "Hypersphere"
    LOWER_DIAGONAL = "LowerDiagonal"
    HIGHAM = "Higham"
    PRINCIPAL = "Principal"


def pseudo_sqrt(matrix: Matrix, sa: SalvagingAlgorithm = SalvagingAlgorithm.NONE) -> Matrix:
    """Square root of the size of ``matrix``.

    # C++ parity: ``pseudoSqrt`` (pseudosqrt.cpp:352-452).

    ``NONE`` and ``PRINCIPAL`` refuse a matrix with a negative eigenvalue. The
    first returns a lower triangular root, the second the symmetric one.
    """
    m = _square(matrix)
    decomposition = SymmetricSchurDecomposition(m)
    eigenvalues = decomposition.eigenvalues()
    vectors = decomposition.eigenvectors()
    if sa is SalvagingAlgorithm.NONE:
        _require_not_negative(eigenvalues, 1.0e-16)
        return cholesky_decomposition(m, True)
    if sa is SalvagingAlgorithm.HIGHAM:
        return cholesky_decomposition(_nearest_correlation_matrix(m), True)
    roots = np.sqrt(np.maximum(eigenvalues, 0.0))
    if sa is SalvagingAlgorithm.PRINCIPAL:
        _require_not_negative(eigenvalues, 10.0 * QL_EPSILON)
        result = matrix_product(vectors, (vectors * roots).T)
        return 0.5 * (result + result.T)
    result = matrix_product(vectors, np.diag(roots))
    _normalize(m, result)
    if sa is not SalvagingAlgorithm.SPECTRAL and bool((eigenvalues < 0.0).any()):
        return _optimize_angles(m, result, sa is SalvagingAlgorithm.LOWER_DIAGONAL)
    return result


def rank_reduced_sqrt(
    matrix: Matrix,
    max_rank: int,
    component_retained_percentage: float = 1.0,
    sa: SalvagingAlgorithm = SalvagingAlgorithm.NONE,
) -> Matrix:
    """Square root with at most ``max_rank`` columns, by principal components.

    # C++ parity: ``rankReducedSqrt`` (pseudosqrt.cpp:455-541).

    Keeps the largest eigenvalues, as many as it takes to reach the given part
    of their sum. The rows are scaled so that the diagonal of ``B @ B.T`` is
    the one of ``matrix``. ``NONE``, ``SPECTRAL`` and ``HIGHAM`` are allowed.
    """
    m = _square(matrix)
    size = m.shape[0]
    qassert.require(component_retained_percentage > 0.0, "no eigenvalues retained")
    qassert.require(component_retained_percentage <= 1.0, "percentage to be retained > 100%")
    qassert.require(max_rank >= 1, "max rank required < 1")

    decomposition = SymmetricSchurDecomposition(m)
    eigenvalues = decomposition.eigenvalues()
    if sa is SalvagingAlgorithm.NONE:
        _require_not_negative(eigenvalues, 1.0e-16)
    elif sa is SalvagingAlgorithm.SPECTRAL:
        eigenvalues = np.maximum(eigenvalues, 0.0)
    elif sa is SalvagingAlgorithm.HIGHAM:
        decomposition = SymmetricSchurDecomposition(_nearest_correlation_matrix(m))
        eigenvalues = decomposition.eigenvalues()
    else:
        qassert.fail("unknown or invalid salvaging algorithm")

    enough = component_retained_percentage * float(np.cumsum(eigenvalues)[-1])
    if component_retained_percentage == 1.0:
        # numerical glitches might cause some factors to be discarded
        enough *= 1.1
    components = float(eigenvalues[0])
    retained_factors = 1
    while components < enough and retained_factors < size:
        components += float(eigenvalues[retained_factors])
        retained_factors += 1
    retained_factors = min(retained_factors, max_rank)

    diagonal: Matrix = np.zeros((size, retained_factors))
    with np.errstate(invalid="ignore"):
        # NaN for an eigenvalue just below zero, as in C++
        np.fill_diagonal(diagonal, np.sqrt(eigenvalues[:retained_factors]))
    result = matrix_product(decomposition.eigenvectors(), diagonal)
    _normalize(m, result)
    return result


def _square(matrix: Matrix) -> Matrix:
    m = np.asarray(matrix, dtype=np.float64)
    rows, columns = m.shape
    qassert.require(rows == columns, f"non square matrix: {rows} rows, {columns} columns")
    return m


def _require_not_negative(eigenvalues: Array, tolerance: float) -> None:
    # they are sorted in decreasing order
    smallest = float(eigenvalues[-1])
    qassert.require(smallest >= -tolerance, f"negative eigenvalue(s) ({smallest:e})")


def _normalize(matrix: Matrix, pseudo: Matrix) -> None:
    """Scale each row so that the squares add up to the diagonal of ``matrix``."""
    for i in range(matrix.shape[0]):
        norm = dot_product(pseudo[i], pseudo[i])
        if norm > 0.0:
            pseudo[i] *= ieee.sqrt(float(matrix[i, i]) / norm)


def _root_of_angles(theta: Array, size: int, lower_diagonal: bool) -> Matrix:
    """Root of a correlation matrix whose rows are points on a sphere, given by their angles."""
    result: Matrix = np.ones((size, size))
    for i in range(size):
        # the last column without a cosine of its own, and the angles of this row
        last = i if lower_diagonal else size - 1
        angles = [float(theta[_angle_index(i, j, size, lower_diagonal)]) for j in range(last)]
        for k in range(size):
            if k > last:
                result[i, k] = 0.0
                continue
            product = 1.0
            for j in range(min(k + 1, last)):
                product *= ieee.cos(angles[j]) if j == k else ieee.sin(angles[j])
            result[i, k] = product
    return result


def _angle_index(i: int, j: int, size: int, lower_diagonal: bool) -> int:
    return i * (i - 1) // 2 + j if lower_diagonal else j * size + i


class _DistanceToTarget(CostFunction):
    """Sum of the squared differences between the matrix of a root and the target."""

    def __init__(self, target: Matrix, deviations: Array, lower_diagonal: bool) -> None:
        self._target: list[list[float]] = target.tolist()
        self._deviations: list[float] = deviations.tolist()
        self._lower_diagonal: bool = lower_diagonal

    def values(self, x: Array) -> Array:
        qassert.fail("values method not implemented")

    def value(self, x: Array) -> float:
        root = _root_of_angles(x, len(self._target), self._lower_diagonal)
        current = matrix_product(root, root.T).tolist()
        error = 0.0
        for row, target_row, di in zip(current, self._target, self._deviations, strict=True):
            for value, target, dj in zip(row, target_row, self._deviations, strict=True):
                difference = value * di * dj - target
                error += difference * difference
        return error


def _optimize_angles(target: Matrix, root: Matrix, lower_diagonal: bool) -> Matrix:
    """Nearest matrix with a root, by the hypersphere or the lower diagonal decomposition.

    # C++ parity: ``hypersphereOptimize`` (pseudosqrt.cpp:143-268).
    """
    size = int(target.shape[0])
    deviations: Array = np.sqrt(np.diag(target))
    if lower_diagonal:
        approximation = matrix_product(root, root.T)
        directions = cholesky_decomposition(approximation, True)
        directions = directions / np.sqrt(np.diag(approximation))[:, np.newaxis]
    else:
        directions = root / deviations[:, np.newaxis]

    number_of_angles = size * (size - 1)
    theta: Array = np.zeros(number_of_angles // 2 if lower_diagonal else number_of_angles)
    for i in range(size):
        count = i if lower_diagonal else size - 1
        angles: list[float] = []
        for j in range(count):
            cosine = _limit(float(directions[i, j]))
            for angle in angles:
                with np.errstate(divide="ignore", invalid="ignore"):
                    cosine = _limit(float(np.float64(cosine) / ieee.sin(angle)))
            angles.append(ieee.acos(cosine))
        if count > 0 and directions[i, count] < 0.0:
            angles[-1] = -angles[-1]
        for j, angle in enumerate(angles):
            theta[_angle_index(i, j, size, lower_diagonal)] = angle

    problem = Problem(_DistanceToTarget(target, deviations, lower_diagonal), NoConstraint(), theta)
    ConjugateGradient().minimize(problem, EndCriteria(100, 10, 1e-8, 1e-8, 1e-8))
    return _root_of_angles(problem.current_value, size, lower_diagonal) * deviations[:, np.newaxis]


def _limit(cosine: float) -> float:
    if cosine > _COSINE_LIMIT:
        return _COSINE_LIMIT
    if cosine < -_COSINE_LIMIT:
        return -_COSINE_LIMIT
    return cosine


def _nearest_correlation_matrix(a: Matrix) -> Matrix:
    """Higham's alternating projections.

    # C++ parity: ``highamImplementation`` (pseudosqrt.cpp:313-349).
    """
    x = last_x = y = last_y = a
    delta: Matrix = np.zeros_like(a)
    for _ in range(_HIGHAM_ITERATIONS):
        r = y - delta
        decomposition = SymmetricSchurDecomposition(r)
        vectors = decomposition.eigenvectors()
        diagonal = np.diag(np.maximum(decomposition.eigenvalues(), 0.0))
        x = matrix_product(matrix_product(vectors, diagonal), vectors.T)
        delta = x - r
        y = x.copy()
        np.fill_diagonal(y, 1.0)
        size_x = _norm_inf(x)
        change = _norm_inf(x - last_x) / size_x if size_x > 0.0 else math.nan
        size_y = _norm_inf(y)
        if max(change, _norm_inf(y - last_y) / size_y, _norm_inf(y - x) / size_y) <= _HIGHAM_TOLERANCE:
            break
        last_x = x
        last_y = y
    # the lower triangle is overwritten, so that the matrix is symmetric
    return np.triu(y) + np.triu(y, 1).T


def _norm_inf(m: Matrix) -> float:
    return float(np.cumsum(np.abs(m), axis=1)[:, -1].max())


__all__ = ["SalvagingAlgorithm", "pseudo_sqrt", "rank_reduced_sqrt"]
