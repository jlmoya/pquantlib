"""Eigenvalues and eigenvectors of tridiagonal matrices.

# C++ parity: test-suite/tqreigendecomposition.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np

from pquantlib.math.matrixutilities.tqr_eigen_decomposition import (
    EigenVectorCalculation,
    TqrEigenDecomposition,
)

from ._tools import Failures


def test_eigen_value_decomposition() -> None:
    diag = np.array([11.0, 7.0, 6.0, 2.0, 0.0])
    sub = np.ones(4)
    expected = (
        11.2467832217139119,
        7.4854967362908535,
        5.5251516080277518,
        2.1811760273123308,
        -0.4386075933448487,
    )
    eigenvalues = TqrEigenDecomposition(diag, sub, EigenVectorCalculation.WITHOUT_EIGEN_VECTOR).eigenvalues()
    failures = Failures()
    for i, value in enumerate(expected):
        failures.within(float(eigenvalues[i]), value, 1.0e-10, i)
    failures.check()


def test_zero_off_diag_eigen_values() -> None:
    diag = np.array([12.0, 9.0, 6.0, 3.0, 0.0])
    zero = TqrEigenDecomposition(diag, np.array([0.0, 1.0, 0.0, 1.0])).eigenvalues()
    small = TqrEigenDecomposition(diag, np.array([1e-14, 1.0, 1e-14, 1.0])).eigenvalues()
    failures = Failures()
    for i in range(len(diag)):
        failures.within(float(zero[i]), float(small[i]), 1.0e-10, i)
    failures.check()


def test_eigen_vector_decomposition() -> None:
    v = TqrEigenDecomposition(np.ones(2), np.ones(1)).eigenvectors()
    assert abs(0.25 + float(v[0, 0]) * float(v[0, 1]) * float(v[1, 0]) * float(v[1, 1])) <= 1.0e-10
