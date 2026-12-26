"""Covariance and correlation, and matrices repaired to be positive semi-definite.

# C++ parity: test-suite/covariance.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np

from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.matrixutilities.get_covariance import CovarianceDecomposition, get_covariance
from pquantlib.math.matrixutilities.pseudo_sqrt import SalvagingAlgorithm, pseudo_sqrt, rank_reduced_sqrt
from pquantlib.math.statistics.sequence_statistics import SequenceStatistics

from ._tools import Failures, norm

_BAD_CORRELATION = np.array([[1.0, 0.9, 0.7], [0.9, 1.0, 0.3], [0.7, 0.3, 1.0]])
_GOOD_CORRELATION = np.array(
    [
        [1.0, 0.894024408508599, 0.696319066114392],
        [0.894024408508599, 1.0, 0.300969036104592],
        [0.696319066114392, 0.300969036104592, 1.0],
    ]
)
_BAD_COVARIANCE = np.array([[0.04000, 0.03240, 0.02240], [0.03240, 0.03240, 0.00864], [0.02240, 0.00864, 0.02560]])


def _close(failures: Failures, calculated: Matrix, expected: Matrix, tolerance: float, name: str) -> None:
    assert calculated.shape == expected.shape
    for i, j in np.ndindex(calculated.shape):
        failures.within(float(calculated[i, j]), float(expected[i, j]), tolerance, name, i, j)


def _check_salvaging(correlation_root: Matrix, covariance_root: Matrix) -> None:
    failures = Failures()
    calculated = matrix_product(correlation_root, correlation_root.T)
    _close(failures, calculated, _GOOD_CORRELATION, 1.0e-10, "correlation")
    error = norm(matrix_product(covariance_root, covariance_root.T) - _BAD_COVARIANCE)
    failures.expect(error <= 4.0e-4, "error while salvaging the covariance matrix", error)
    failures.check()


def test_rank_reduction() -> None:
    _check_salvaging(
        rank_reduced_sqrt(_BAD_CORRELATION, 3, 1.0, SalvagingAlgorithm.SPECTRAL),
        rank_reduced_sqrt(_BAD_COVARIANCE, 3, 1.0, SalvagingAlgorithm.SPECTRAL),
    )


def test_salvaging_matrix() -> None:
    _check_salvaging(
        pseudo_sqrt(_BAD_CORRELATION, SalvagingAlgorithm.SPECTRAL),
        pseudo_sqrt(_BAD_COVARIANCE, SalvagingAlgorithm.SPECTRAL),
    )


def test_covariance() -> None:
    expected_correlation = np.array([[1.0, 0.9970544855015813], [0.9970544855015813, 1.0]])
    s = SequenceStatistics(2)
    for row in ([3.0, 9.0], [2.0, 7.0], [4.0, 12.0], [5.0, 15.0], [6.0, 17.0]):
        s.add(row, 1.0)
    std = s.standard_deviation()

    expected_covariance = np.empty((2, 2))
    for i in range(2):
        expected_covariance[i, i] = std[i] * std[i]
        for j in range(i):
            value = float(expected_correlation[i, j]) * std[i] * std[j]
            expected_covariance[i, j] = expected_covariance[j, i] = value

    failures = Failures()
    _close(failures, s.correlation(), expected_correlation, 1.0e-10, "SequenceStatistics correlation")
    _close(failures, s.covariance(), expected_covariance, 1.0e-10, "SequenceStatistics covariance")
    _close(failures, get_covariance(std, expected_correlation), expected_covariance, 1.0e-10, "get_covariance")

    decomposition = CovarianceDecomposition(expected_covariance)
    for i in range(2):
        failures.within(float(decomposition.standard_deviations()[i]), std[i], 1.0e-16, "standard deviation", i)
    _close(failures, decomposition.correlation_matrix(), expected_correlation, 1.0e-14, "decomposed correlation")
    failures.check()
