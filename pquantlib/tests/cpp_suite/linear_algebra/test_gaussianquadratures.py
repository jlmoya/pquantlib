"""Gaussian quadratures in one and in more dimensions.

# C++ parity: test-suite/gaussianquadratures.cpp (v1.44.1). The cases of the weights at large orders are in
# ``tests/math/integrals/test_gaussian_weights.py``, the one of the moment-based polynomials is in
# ``tests/math/integrals/test_moment_based_polynomials.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from pquantlib.experimental.math.gaussian_noncentral_chisquared_polynomial import (
    GaussNonCentralChiSquaredPolynomial,
)
from pquantlib.math.array import Array, dot_product, total
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.distributions.boost_non_central_chi_squared import BoostNonCentralChiSquared
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.integrals.gauss_laguerre_cosine_polynomial import (
    GaussLaguerreCosinePolynomial,
    GaussLaguerreSinePolynomial,
)
from pquantlib.math.integrals.gaussian_quadrature import (
    GaussChebyshev2ndIntegration,
    GaussChebyshevIntegration,
    GaussGegenbauerIntegration,
    GaussHermiteIntegration,
    GaussHyperbolicIntegration,
    GaussianQuadrature,
    GaussLaguerreIntegration,
    GaussLegendreIntegration,
    MultiDimGaussianIntegration,
)
from pquantlib.math.integrals.tabulated_gauss_legendre import TabulatedGaussLegendre
from pquantlib.math.matrix import Matrix, determinant, inverse, matrix_product
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng

from ._tools import Failures

_NORMAL = NormalDistribution()


def _inv_exp(x: float) -> float:
    return math.exp(-x)


def _x_inv_exp(x: float) -> float:
    return x * math.exp(-x)


def _test_single(
    failures: Failures, quad: GaussianQuadrature, name: str, f: Callable[[float], float], expected: float
) -> None:
    failures.within(quad(f), expected, 1.0e-4, type(quad).__name__, quad.order(), name)


def test_jacobi() -> None:
    failures = Failures()
    cumulative = CumulativeNormalDistribution()
    for quad in (
        GaussLegendreIntegration(16),
        GaussChebyshevIntegration(130),
        GaussChebyshev2ndIntegration(130),
        GaussGegenbauerIntegration(50, 0.55),
    ):
        _test_single(failures, quad, "1", lambda _: 1.0, 2.0)
        _test_single(failures, quad, "x", lambda x: x, 0.0)
        _test_single(failures, quad, "x^2", lambda x: x * x, 2 / 3.0)
        _test_single(failures, quad, "sin(x)", math.sin, 0.0)
        _test_single(failures, quad, "cos(x)", math.cos, math.sin(1.0) - math.sin(-1.0))
        _test_single(failures, quad, "Gaussian(x)", _NORMAL, cumulative(1.0) - cumulative(-1.0))
    failures.check()


def test_laguerre() -> None:
    failures = Failures()
    for quad in (GaussLaguerreIntegration(16), GaussLaguerreIntegration(150, 0.01)):
        _test_single(failures, quad, "exp(-x)", _inv_exp, 1.0)
        _test_single(failures, quad, "x*exp(-x)", _x_inv_exp, 1.0)
        _test_single(failures, quad, "Gaussian(x)", _NORMAL, 0.5)
    _test_single(failures, GaussLaguerreIntegration(16, 1.0), "x*exp(-x)", _x_inv_exp, 1.0)
    _test_single(failures, GaussLaguerreIntegration(32, 0.9), "x*exp(-x)", _x_inv_exp, 1.0)
    failures.check()


def test_hermite() -> None:
    failures = Failures()
    _test_single(failures, GaussHermiteIntegration(16), "Gaussian(x)", _NORMAL, 1.0)
    _test_single(failures, GaussHermiteIntegration(16, 0.5), "x*Gaussian(x)", lambda x: x * _NORMAL(x), 0.0)
    _test_single(failures, GaussHermiteIntegration(64, 0.9), "x*x*Gaussian(x)", lambda x: x * x * _NORMAL(x), 1.0)
    failures.check()


def test_hyperbolic() -> None:
    failures = Failures()
    _test_single(failures, GaussHyperbolicIntegration(16), "1/cosh(x)", lambda x: 1 / math.cosh(x), math.pi)
    _test_single(failures, GaussHyperbolicIntegration(16), "x/cosh(x)", lambda x: x / math.cosh(x), 0.0)
    failures.check()


def test_tabulated() -> None:
    functions: tuple[tuple[str, Callable[[float], float], float], ...] = (
        ("x", lambda x: x, 0.0),
        ("x^2", lambda x: x * x, 2.0 / 3.0),
        ("x^3", lambda x: x * x * x, 0.0),
        ("x^4", lambda x: x * x * x * x, 2.0 / 5.0),
    )
    quad = TabulatedGaussLegendre()
    failures = Failures()
    for name, f, expected in functions:
        for order in (6, 7, 12, 20):
            quad.set_order(order)
            failures.within(quad(f), expected, 1.0e-13, name, order)
    failures.check()


def test_gauss_laguerre_cosine_polynomial() -> None:
    failures = Failures()
    for quad in (
        GaussianQuadrature(16, GaussLaguerreCosinePolynomial(0.2)),
        GaussianQuadrature(16, GaussLaguerreSinePolynomial(0.2)),
    ):
        _test_single(failures, quad, "exp(-x)", _inv_exp, 1.0)
        _test_single(failures, quad, "x*exp(-x)", _x_inv_exp, 1.0)
    failures.check()


def test_non_central_chi_squared() -> None:
    failures = Failures()
    chi41 = BoostNonCentralChiSquared(4.0, 1.0)
    _test_single(
        failures,
        GaussianQuadrature(2, GaussNonCentralChiSquaredPolynomial(4.0, 1.0)),
        "x^2 * nonCentralChiSquared(4, 1)(x)",
        lambda x: x * x * chi41.pdf(x),
        37.0,
    )
    chi11 = BoostNonCentralChiSquared(1.0, 1.0)
    _test_single(
        failures,
        GaussianQuadrature(14, GaussNonCentralChiSquaredPolynomial(1.0, 1.0)),
        "x * sin(0.1*x)*exp(0.3*x)*nonCentralChiSquared(1, 1)(x)",
        lambda x: x * math.sin(0.1 * x) * math.exp(0.3 * x) * chi11.pdf(x),
        17.408092,
    )
    failures.check()


def test_non_central_chi_squared_sum_of_nodes() -> None:
    # Walter Gautschi, How and How not to check Gaussian Quadrature Formulae
    # https://www.cs.purdue.edu/homes/wxg/selected_works/section_08/084.pdf
    #
    # Expected results have been calculated with a multi precision library
    # following the description of test #4 in the paper above.
    expected = (
        47.53491786730293,
        70.6103295419633383,
        98.0593406849441607,
        129.853401537905341,
        165.96963582663912,
        206.389183233992043,
    )
    polynomial = GaussNonCentralChiSquaredPolynomial(4.0, 1.0)
    failures = Failures()
    for n in range(4, 10):
        failures.within(total(GaussianQuadrature(n, polynomial).x().tolist()), expected[n - 4], 1e-5, n)
    failures.check()


def _hermite(ns: list[int]) -> MultiDimGaussianIntegration:
    return MultiDimGaussianIntegration(ns, GaussHermiteIntegration)


def _random_matrix(n: int, rng: MersenneTwisterUniformRng) -> Matrix:
    a = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            a[i, j] = i + 1 if i == j else rng.next_real()
    return a


def test_multi_dimensional_gauss_integration() -> None:
    failures = Failures()

    def normal(x: Array) -> float:
        return math.exp(-dot_product(x, x))

    for n in range(1, 5):
        calculated = _hermite(list(range(1, n + 1)))(normal)
        failures.within(calculated, math.sqrt(math.pow(math.pi, n)), 1e4 * QL_EPSILON, "normal", n)

    # some Gaussian integrals, https://en.wikipedia.org/wiki/Gaussian_integral
    rng = MersenneTwisterUniformRng(1234)
    ns = [20, 28, 16, 22]
    for n, tolerance in enumerate((1e-8, 1e-6, 1e-2, 5e-2), start=1):
        # symmetric positive-definite matrix
        a = _random_matrix(n, rng)
        m = matrix_product(a, a.T)
        calculated = _hermite(ns[:n])(lambda x, m=m: math.exp(-0.5 * dot_product(x, matrix_product(m, x))))
        expected = math.sqrt(determinant(2.0 * math.pi * inverse(m)))
        failures.within(calculated, expected, tolerance, "dimensions", n)

    a = _random_matrix(3, rng)
    m = matrix_product(a, a.T)
    inv_m = inverse(m)
    sqrt_det = math.sqrt(determinant(2.0 * math.pi * inv_m))
    quad_high = _hermite([22, 18, 26])
    quad2 = _hermite([2, 2, 2])
    inv_a = inverse(a.T)
    for i in range(3):
        for j in range(3):
            expected = sqrt_det * float(inv_m[i, j])

            def f_high(x: Array, i: int = i, j: int = j) -> float:
                return float(x[i]) * float(x[j]) * math.exp(-0.5 * dot_product(x, matrix_product(m, x)))

            failures.within(quad_high(f_high), expected, 1e-4, "high order", i, j)

            def f2(x: Array, i: int = i, j: int = j) -> float:
                f = matrix_product(math.sqrt(2.0) * inv_a, x)
                return float(f[i]) * float(f[j]) * math.exp(-dot_product(x, x))

            calculated = quad2(f2) * determinant(math.sqrt(2.0) * inv_a)
            failures.within(calculated, expected, QL_EPSILON * 1e4, "order 2", i, j)
    failures.check()
