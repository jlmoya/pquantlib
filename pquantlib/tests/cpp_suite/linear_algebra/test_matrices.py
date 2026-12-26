"""Matrices: decompositions, inverses, square roots, iterative solvers and reflections.

# C++ parity: test-suite/matrices.cpp (v1.44.1). ``testMoorePenroseInverse`` is in
# ``tests/experimental/math/test_special_functions.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from pquantlib.math.array import Array, dot_product, norm2
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.matrix import Matrix, determinant, inverse, matrix_product
from pquantlib.math.matrixutilities.basis_incomplete_ordered import OrthogonalProjections
from pquantlib.math.matrixutilities.bicgstab import BiCGstab
from pquantlib.math.matrixutilities.cholesky import cholesky_decomposition, cholesky_solve_for
from pquantlib.math.matrixutilities.gmres import GMRES
from pquantlib.math.matrixutilities.householder import HouseholderReflection, HouseholderTransformation
from pquantlib.math.matrixutilities.pseudo_sqrt import SalvagingAlgorithm, pseudo_sqrt
from pquantlib.math.matrixutilities.qr_decomposition import qr_decomposition, qr_solve
from pquantlib.math.matrixutilities.sparse_matrix import prod
from pquantlib.math.matrixutilities.svd import SVD
from pquantlib.math.matrixutilities.symmetric_schur_decomposition import SymmetricSchurDecomposition
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng

from ._tools import Failures, norm


def _matrix(*rows: list[float]) -> Matrix:
    return np.array(rows, dtype=np.float64)


I = np.eye(3)  # noqa: E741
M1 = _matrix([1.0, 0.9, 0.7], [0.9, 1.0, 0.4], [0.7, 0.4, 1.0])
M2 = _matrix([1.0, 0.9, 0.7], [0.9, 1.0, 0.3], [0.7, 0.3, 1.0])
M3 = _matrix([1, 2, 3, 4], [2, 0, 2, 1], [0, 1, 0, 0])
M4 = _matrix([1, 2, 400], [2, 0, 1], [30, 2, 0], [2, 0, 1.05])
# from Higham - nearest correlation matrix
M5 = _matrix([2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 2])
# from Higham - nearest correlation matrix to M5
M6 = _matrix(
    [1, -0.8084124981, 0.1915875019, 0.106775049],
    [-0.8084124981, 1, -0.6562326948, 0.1915875019],
    [0.1915875019, -0.6562326948, 1, -0.8084124981],
    [0.106775049, 0.1915875019, -0.8084124981, 1],
)
M7 = _matrix([1.0, 0.3, 0.2], [0.9, 1.0, 0.4], [0.7, 1.2, 1.0])


def _times(m: Matrix) -> Callable[[Array], Array]:
    return lambda x: matrix_product(m, x)


def test_eigenvectors() -> None:
    failures = Failures()
    for name, m in (("M1", M1), ("M2", M2)):
        decomposition = SymmetricSchurDecomposition(m)
        eigenvalues, eigenvectors = decomposition.eigenvalues(), decomposition.eigenvectors()
        for i in range(3):
            v = eigenvectors[:, i]
            error = norm(matrix_product(m, v) - eigenvalues[i] * v)
            failures.expect(error <= 1.0e-15, name, "definition of eigenvector", i, "not satisfied:", error)
            failures.expect(i == 0 or eigenvalues[i] < eigenvalues[i - 1], name, "not ordered", eigenvalues)
        error = norm(matrix_product(eigenvectors, eigenvectors.T) - I)
        failures.expect(error <= 1.0e-15, name, "eigenvectors not normalized:", error)
    failures.check()


def test_sqrt() -> None:
    m = pseudo_sqrt(M1, SalvagingAlgorithm.NONE)
    assert norm(matrix_product(m, m.T) - M1) <= 1.0e-12


def test_higham_sqrt() -> None:
    calculated = pseudo_sqrt(M5, SalvagingAlgorithm.HIGHAM)
    expected = pseudo_sqrt(M6, SalvagingAlgorithm.NONE)
    assert norm(expected - calculated) <= 1.0e-4


def test_svd() -> None:
    tolerance = 1.0e-12
    failures = Failures()
    for name, a in (("M1", M1), ("M2", M2), ("M3", M3), ("M4", M4)):
        svd = SVD(a)
        u, s, v = svd.u(), svd.s(), svd.v()
        singular_values = svd.singular_values()
        for i in range(s.shape[0]):
            failures.expect(s[i, i] == singular_values[i], name, "S not consistent with s")
        for what, error in (
            ("U not orthogonal", norm(matrix_product(u.T, u) - I)),
            ("V not orthogonal", norm(matrix_product(v.T, v) - I)),
            ("product does not recover A", norm(matrix_product(matrix_product(u, s), v.T) - a)),
        ):
            failures.expect(error <= tolerance, name, what, error)
    failures.check()


def test_qr_decomposition() -> None:
    tolerance = 1.0e-12
    failures = Failures()
    for name, a in (
        ("M1", M1),
        ("M2", M2),
        ("I", I),
        ("M3", M3),
        ("M3^T", M3.T),
        ("M4", M4),
        ("M4^T", M4.T),
        ("M5", M5),
    ):
        ipvt, q, r = qr_decomposition(a, True)
        p: Matrix = np.zeros((a.shape[1], a.shape[1]))
        for i in range(p.shape[1]):
            p[ipvt[i], i] = 1.0
        error = norm(matrix_product(q, r) - matrix_product(a, p))
        failures.expect(error <= tolerance, name, "Q*R does not match A*P", error)

        _, q, r = qr_decomposition(a, False)
        error = norm(matrix_product(q, r) - a)
        failures.expect(error <= tolerance, name, "Q*R does not match A", error)
    failures.check()


def _least_squares_by_svd(a: Matrix, b: Array) -> Array:
    n: int = a.shape[1]
    svd = SVD(a)
    u, v, w = svd.u(), svd.v(), svd.singular_values()
    result: Array = np.zeros(n)
    for i in range(n):
        if w[i] > n * QL_EPSILON:
            result = result + dot_product(u[:, i], b) / float(w[i]) * v[:, i]
    return result


def test_qr_solve() -> None:
    tolerance = 1.0e-12
    rng = MersenneTwisterUniformRng(1234)
    big: Matrix = np.zeros((50, 100))
    for i in range(50):
        big[i, i] = i + 1.0
    random = rng.next_reals(50 * 200).reshape(50, 200)

    failures = Failures()
    for name, a in (
        ("M1", M1),
        ("M2", M2),
        ("M3", M3),
        ("M3^T", M3.T),
        ("M4", M4),
        ("M4^T", M4.T),
        ("M5", M5),
        ("I", I),
        ("M7", M7),
        ("big", big),
        ("big^T", big.T),
        ("random", random),
        ("random^T", random.T),
    ):
        rows, columns = a.shape
        for k in range(10):
            b = rng.next_reals(rows)
            x = qr_solve(a, b, True)
            if columns >= rows:
                error = norm(matrix_product(a, x) - b)
                failures.expect(error <= tolerance, name, k, "A*x does not match b", error)
            else:
                error = norm(_least_squares_by_svd(a, b) - x)
                failures.expect(error <= tolerance, name, k, "least square solution does not match", error)
    failures.check()


def test_inverse() -> None:
    tolerance = 1.0e-12
    failures = Failures()
    for name, a in (("M1", M1), ("M2", M2), ("I", I), ("M5", M5)):
        inverted = inverse(a)
        identity = np.eye(a.shape[0])
        for what, product in (
            ("inverse(A)*A", matrix_product(inverted, a)),
            ("A*inverse(A)", matrix_product(a, inverted)),
        ):
            error = norm(product - identity)
            failures.expect(error <= tolerance, name, what, "does not recover the unit matrix", error)
    failures.check()


def test_determinant() -> None:
    tolerance = 1e-10
    failures = Failures()
    # expected results calculated with octave
    for name, m, expected in (
        ("M1", M1, 0.044),
        ("M2", M2, -0.012),
        ("M5", M5, 5.0),
        ("M6", M6, 5.7621e-11),
        ("I", I, 1.0),
    ):
        failures.within(determinant(m), expected, tolerance, name)

    rng = MersenneTwisterUniformRng(1234)
    for j in range(100):
        m = rng.next_reals(9).reshape(3, 3)
        if j % 3 == 0:
            # every third matrix is a singular matrix
            m[int(3 * rng.next_real())] = 0.0
        (a, b, c), (d, e, f), (g, h, i) = m.tolist()
        expected = a * e * i + b * f * g + c * d * h - (g * e * c + h * f * a + i * d * b)
        failures.within(determinant(m), expected, tolerance, "random matrix", j)
    failures.check()


def test_orthogonal_projection() -> None:
    dimension, number_vectors = 1000, 50
    acceptable = 1e-11
    test = MersenneTwisterUniformRng(1).next_reals(number_vectors * dimension).reshape(number_vectors, dimension)
    projector = OrthogonalProjections(test, 100.0, 1e-6)
    valid = projector.valid_vectors()

    failures = Failures()
    for i in range(number_vectors):
        if not valid[i]:
            continue
        # check output vector i is orthogonal to all other vectors
        projected = np.array(projector.get_vector(i))
        for j in range(number_vectors):
            if valid[j] and i != j:
                product = dot_product(test[j], projected)
                failures.expect(abs(product) <= acceptable, i, j, "not orthogonal", product)
        difference = dot_product(projected, test[i]) - dot_product(test[i], test[i])
        failures.expect(abs(difference) <= acceptable, i, "projection size", difference)
    failures.check()


def test_cholesky_decomposition() -> None:
    # The eigenvalues of this matrix are
    # 0.0438523; 0.0187376; 0.000245617; 0.000127656; 8.35899e-05; 6.14215e-05;
    # 1.94241e-05; 1.14417e-06; 9.79481e-18; 1.31141e-18; 5.81155e-19
    m = _matrix(
        [6.4e-05, 5.28e-05, 2.28e-05, 0.00032, 0.00036, 6.4e-05,
         6.3968010664e-06, 7.2e-05, 7.19460269899e-06, 1.2e-05,
         1.19970004999e-06],
        [5.28e-05, 0.000121, 1.045e-05, 0.00044, 0.000165, 2.2e-05,
         2.19890036657e-06, 1.65e-05, 1.64876311852e-06, 1.1e-05,
         1.09972504583e-06],
        [2.28e-05, 1.045e-05, 9.025e-05, 0, 0.0001425, 9.5e-06,
         9.49525158294e-07, 2.85e-05, 2.84786356835e-06, 4.75e-06,
         4.74881269789e-07],
        [0.00032, 0.00044, 0, 0.04, 0.009, 0.0008, 7.996001333e-05, 0.0006,
         5.99550224916e-05, 0.0001, 9.99750041661e-06],
        [0.00036, 0.000165, 0.0001425, 0.009, 0.0225, 0.0003, 2.99850049987e-05,
         0.001125, 0.000112415667172, 0.000225, 2.24943759374e-05],
        [6.4e-05, 2.2e-05, 9.5e-06, 0.0008, 0.0003, 0.0001, 9.99500166625e-06,
         7.5e-05, 7.49437781145e-06, 2e-05, 1.99950008332e-06],
        [6.3968010664e-06, 2.19890036657e-06, 9.49525158294e-07,
         7.996001333e-05, 2.99850049987e-05, 9.99500166625e-06,
         9.99000583083e-07, 7.49625124969e-06, 7.49063187129e-07,
         1.99900033325e-06, 1.99850066645e-07],
        [7.2e-05, 1.65e-05, 2.85e-05, 0.0006, 0.001125, 7.5e-05,
         7.49625124969e-06, 0.000225, 2.24831334343e-05, 1.5e-05,
         1.49962506249e-06],
        [7.19460269899e-06, 1.64876311852e-06, 2.84786356835e-06,
         5.99550224916e-05, 0.000112415667172, 7.49437781145e-06,
         7.49063187129e-07, 2.24831334343e-05, 2.24662795123e-06,
         1.49887556229e-06, 1.49850090584e-07],
        [1.2e-05, 1.1e-05, 4.75e-06, 0.0001, 0.000225, 2e-05, 1.99900033325e-06,
         1.5e-05, 1.49887556229e-06, 2.5e-05, 2.49937510415e-06],
        [1.19970004999e-06, 1.09972504583e-06, 4.74881269789e-07,
         9.99750041661e-06, 2.24943759374e-05, 1.99950008332e-06,
         1.99850066645e-07, 1.49962506249e-06, 1.49850090584e-07,
         2.49937510415e-06, 2.49875036451e-07],
    )  # fmt: skip
    c = cholesky_decomposition(m, True)
    replicated = matrix_product(c, c.T)
    assert not np.isnan(replicated).any()
    assert np.max(np.abs(m - replicated)) <= 1.0e-12


def test_iterative_solvers() -> None:
    b = np.array([1.0, 0.5, 3.0])
    tolerance = 1e4 * QL_EPSILON
    m1 = _times(M1)

    def error(x: Array) -> float:
        return norm2(m1(x) - b) / norm2(b)

    failures = Failures()

    def check(what: str, x: Array) -> None:
        failures.expect(error(x) <= tolerance, what, "relative error", error(x))

    check("BiCGstab", BiCGstab(m1, 3, tolerance).solve(b).x)

    u = GMRES(m1, 3, tolerance).solve(b, b)
    check("GMRES", u.x)
    for expected in u.errors:
        x = GMRES(m1, 10, 1.01 * expected).solve(b, b).x
        failures.within(error(x), expected, tolerance, "solution error of GMRES")

    check("GMRES with exact preconditioning", GMRES(m1, 1, tolerance, _times(inverse(M1))).solve(b, b).x)
    check("GMRES with nonsense preconditioning", GMRES(m1, 3, tolerance, m1).solve(b, b).x)
    failures.check()


def test_initializers() -> None:
    empty: Matrix = np.empty((0, 0))
    assert empty.shape == (0, 0)

    m = _matrix([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert m.shape == (2, 3)
    assert [m[0, 0], m[0, 1], m[0, 2]] == [1.0, 2.0, 3.0]
    assert [m[1, 0], m[1, 1], m[1, 2]] == [4.0, 5.0, 6.0]


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
def test_sparse_matrix_memory() -> None:
    m = cast("Any", csr_matrix((8, 4), dtype=np.float64))

    def coordinates() -> list[tuple[int, int, float]]:
        """Row, column and value of what is stored, row by row and from left to right."""
        return [
            (row, int(m.indices[k]), float(m.data[k]))
            for row in range(m.shape[0])
            for k in range(m.indptr[row], m.indptr[row + 1])
        ]

    assert m.shape == (8, 4)
    assert coordinates() == []

    m[3, 1] = 42
    assert coordinates() == [(3, 1, 42.0)]

    m[1, 2] = 6
    assert coordinates() == [(1, 2, 6.0), (3, 1, 42.0)]

    y = prod(m, np.array([1.0, 2.0, 3.0, 4.0]))
    assert y.tolist() == [0.0, 18.0, 0.0, 84.0]

    m[3, 2] = 43
    assert coordinates() == [(1, 2, 6.0), (3, 1, 42.0), (3, 2, 43.0)]

    m[7, 3] = 44
    assert coordinates() == [(1, 2, 6.0), (3, 1, 42.0), (3, 2, 43.0), (7, 3, 44.0)]
    assert m.nnz == 4


def test_wide_sparse_product_keeps_input_length() -> None:
    m = csr_matrix(([42.0, 6.0], ([3, 1], [1, 2])), shape=(4, 8))
    y = prod(m, np.arange(1.0, 9.0))
    assert y.tolist() == [0.0, 18.0, 0.0, 84.0, 0.0, 0.0, 0.0, 0.0]


def test_operators() -> None:
    m: Matrix = np.full((2, 3), 4.0)
    failures = Failures()
    for name, calculated, expected in (
        ("-m", -m, -4.0),
        ("m + m", m + m, 8.0),
        ("m - m", m - m, 0.0),
        ("m * x", m * 1.5, 6.0),
        ("x * m", 1.5 * m, 6.0),
        ("m / x", m / 2.0, 2.0),
    ):
        failures.close_arrays(calculated, np.full((2, 3), expected), 100 * QL_EPSILON, name)
    failures.check()


def _test_correlation_matrix(n: int) -> Matrix:
    rho: Matrix = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            rho[i, j] = rho[j, i] = math.exp(
                -0.1 * abs(float(i) - float(j)) - (0.02 * (i + j) if i != j else 0.0)
            )
    return rho


def test_principal_matrix_sqrt() -> None:
    failures = Failures()
    for n in (1, 4, 10, 40):
        rho = _test_correlation_matrix(n)
        root = pseudo_sqrt(rho, SalvagingAlgorithm.PRINCIPAL)
        failures.close_arrays(root, root.T, 1e3 * QL_EPSILON, n, "symmetric")
        failures.close_arrays(matrix_product(root, root), rho, 1e5 * QL_EPSILON, n, "square root")
    failures.check()


def test_cholesky_solver_for() -> None:
    rng = MersenneTwisterUniformRng(1234)
    failures = Failures()
    for n in (1, 4, 10, 25, 50):
        b = rng.next_reals(n)
        rho = _test_correlation_matrix(n)
        x = cholesky_solve_for(cholesky_decomposition(rho), b)
        failures.small(norm2(np.abs(matrix_product(rho, x) - b)), 20 * math.sqrt(n) * QL_EPSILON, n)
    failures.check()


def test_cholesky_solver_for_incomplete() -> None:
    rho: Matrix = np.zeros((4, 4))
    rho[0, 0] = rho[1, 1] = 1.0
    rho[0, 1] = rho[1, 0] = 0.9
    root = cholesky_decomposition(rho, True)
    failures = Failures()
    failures.close_arrays(matrix_product(root, root.T), rho, 100 * QL_EPSILON)
    failures.check()


def _expect_small_difference(
    failures: Failures, actual: Array, expected: Array, tolerance: float, *context: object
) -> None:
    assert actual.shape == expected.shape
    for i, difference in enumerate((actual - expected).tolist()):
        failures.small(difference, tolerance, *context, "element", i)


def test_householder_transformation() -> None:
    rng = MersenneTwisterUniformRng(1234)
    failures = Failures()
    for i in range(1, 10):
        draws = rng.next_reals(2 * i) - 0.5
        v, x = draws[::2], draws[1::2]
        expected = matrix_product(np.eye(i) - 2.0 * np.multiply.outer(v, v), x)
        _expect_small_difference(failures, HouseholderTransformation(v)(x), expected, 1e4 * QL_EPSILON, i)
    failures.check()


def test_householder_reflection() -> None:
    tolerance = 1e4 * QL_EPSILON

    def e(n: int, m: int = 0) -> Array:
        result: Array = np.zeros(n)
        result[m] = 1.0
        return result

    failures = Failures()
    reflection = HouseholderReflection(e(5))
    for i in range(5):
        for what, a, length in (
            ("unit", e(5, i), 1.0),
            ("pi", math.pi * e(5, i), math.pi),
            ("sum", e(5, i) + e(5), 2.0 if i == 0 else math.sqrt(2.0)),
        ):
            _expect_small_difference(failures, reflection(a), length * e(5), tolerance, what, i)

    # limits
    reflection = HouseholderReflection(e(3))
    x = 10.0
    while x > 1e-50:
        for z in (0.0, 1e-3):
            expected = math.sqrt(10.0 * 10.0 + x * x + z * z) * e(3)
            _expect_small_difference(
                failures, reflection(np.array([10.0, x, z])), expected, tolerance, "limit", x, z
            )
        x *= 0.1

    rng = MersenneTwisterUniformRng(1234)
    for i in range(100):
        v = rng.next_reals(3) - 0.5
        u = HouseholderTransformation(v / norm2(v)).get_matrix()
        eu = matrix_product(u, e(3, i % 3))
        a = rng.next_reals(3) - 0.5
        h = HouseholderTransformation(HouseholderReflection(eu).reflection_vector(a)).get_matrix()
        _expect_small_difference(
            failures,
            matrix_product(matrix_product(u, h), a),
            norm2(a) * e(3, i % 3),
            tolerance,
            "random",
            i,
        )
    failures.check()
