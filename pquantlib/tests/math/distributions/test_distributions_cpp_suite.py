"""The cases that C++ v1.44.1 added to test-suite/distributions.cpp, and the ends of the domains against C++.

Reference: migration-harness/references/java/math/distributions/distribution/edges.json
Probe:     migration-harness/cpp/probes/java/math/distributions/distribution_edges_probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.binomial_distribution import (
    BinomialDistribution,
    CumulativeBinomialDistribution,
    binomial_coefficient,
    binomial_coefficient_ln,
    peizer_pratt_method2_inversion,
)
from pquantlib.math.distributions.bivariate_student_t_distribution import (
    BivariateCumulativeStudentDistribution,
)
from pquantlib.math.distributions.chi_square_distribution import (
    CumulativeChiSquareDistribution,
    NonCentralCumulativeChiSquareDistribution,
)
from pquantlib.math.distributions.cumulative_normal_distribution import (
    CumulativeNormalDistribution,
    MaddockCumulativeNormal,
)
from pquantlib.math.distributions.gamma_distribution import CumulativeGammaDistribution, GammaFunction
from pquantlib.math.distributions.inverse_cumulative_normal import (
    InverseCumulativeNormal,
    MaddockInverseCumulativeNormal,
    MoroInverseCumulativeNormal,
)
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.distributions.poisson_distribution import InverseCumulativePoisson, PoissonDistribution
from pquantlib.math.distributions.student_t_distribution import (
    CumulativeStudentDistribution,
    InverseCumulativeStudent,
    StudentDistribution,
)
from pquantlib.math.error_function import ErrorFunction
from pquantlib.testing import reference_reader

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/math/distributions/distribution/edges")["cases"]
}
_QL_MIN_REAL = -QL_MAX_REAL

type _Table = list[tuple[float | str, float | str]]


def _check(table: _Table, f: Callable[[float], float], absolute: float = 0.0) -> None:
    """f at each x of the table against the value or the error of C++."""
    for x, expected in table:
        _check_value(lambda x=x: f(float(x)), expected, f"at {x}", absolute)


def _check_value(f: Callable[[], float], expected: float | str, where: str = "", absolute: float = 0.0) -> None:
    if isinstance(expected, str) and expected.startswith("error"):
        with pytest.raises(LibraryException) as error:
            f()
        if expected.startswith("error: "):
            assert str(error.value) == expected.removeprefix("error: "), where
        return
    actual, e = f(), float(expected)
    if math.isnan(e):
        assert math.isnan(actual), where
    else:
        assert __import__('tolspy3').under((actual), (e), (max(1.0e-12 * abs(e), absolute)), False, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:76'), f"{where}: {actual}, C++ {e}"


def _close(actual: float, expected: float, percent: float) -> None:
    """BOOST_CHECK_CLOSE"""
    difference = abs(actual - expected)
    limit = percent / 100.0
    assert difference <= limit * abs(actual), (actual, expected)
    assert difference <= limit * abs(expected), (actual, expected)


def _by_x(table: _Table) -> dict[float, float]:
    return {float(x): float(v) for x, v in table}


# --- the C++ cases --------------------------------------------------------------------------------------------------


def test_inverse_cumulative_normal() -> None:
    inverse = InverseCumulativeNormal()
    for p in (0.0, 1.0, QL_EPSILON, 1.0 - QL_EPSILON):
        assert math.isfinite(inverse(p))
    assert inverse(0.0) < 0.0 < inverse(1.0)
    _close(inverse(0.02425), -1.972961049, 1.0e-6)
    _close(inverse(0.97575), 1.972961049, 1.0e-6)
    _close(inverse(0.1), -inverse(0.9), 1.0e-12)

    assert inverse(-0.5 * QL_EPSILON) == _QL_MIN_REAL
    for p in (-2.0 * QL_EPSILON, 1.0 + 100.0 * QL_EPSILON, -1.0e-8, 1.0 + 1.0e-4):
        with pytest.raises(LibraryException):
            inverse(p)

    probabilities = (1.0e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 - 1.0e-6)
    values = [inverse(p) for p in probabilities]
    assert all(a < b for a, b in zip([-QL_MAX_REAL, *values], values, strict=False))
    shifted = InverseCumulativeNormal(3.0, 2.0)
    for p, value in zip(probabilities, values, strict=True):
        _close(shifted(p), 3.0 + 2.0 * value, 1.0e-12)
    for sigma in (-1.0, math.nan):
        with pytest.raises(LibraryException):
            InverseCumulativeNormal(0.0, sigma)


def test_moro_inverse_cumulative_normal() -> None:
    inverse, moro = InverseCumulativeNormal(), MoroInverseCumulativeNormal()
    boost = _by_x(_CASES["boost normal"]["quantile"])
    assert math.isfinite(moro(QL_EPSILON))
    assert math.isfinite(moro(1.0 - QL_EPSILON))
    for p in (0.0, 1.0, -1.0e-8, 1.0 + 1.0e-8):
        with pytest.raises(LibraryException):
            moro(p)
    # the approximation changes at 0.08 and 0.92
    for p in (0.08, 0.080001, 0.919999, 0.92):
        assert math.isfinite(moro(p))
        _close(moro(p), inverse(p), 1.0e-3)
        _close(moro(p), boost[p], 1.0e-3)
    assert __import__('tolspy3').under((moro(0.080001) - moro(0.08)), (inverse(0.080001) - inverse(0.08)), (1.0e-4), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:132')
    assert __import__('tolspy3').under((moro(0.92) - moro(0.919999)), (inverse(0.92) - inverse(0.919999)), (1.0e-4), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:133')
    for sigma in (-1.0, math.nan):
        with pytest.raises(LibraryException):
            MoroInverseCumulativeNormal(0.0, sigma)


def test_maddock_normal_distributions() -> None:
    inverse, cumulative = MaddockInverseCumulativeNormal(), MaddockCumulativeNormal()
    shifted_inverse, shifted_cumulative = MaddockInverseCumulativeNormal(3.0, 2.0), MaddockCumulativeNormal(3.0, 2.0)
    boost = _by_x(_CASES["boost normal"]["quantile"])
    boost_shifted = _by_x(_CASES["boost normal"]["shifted_quantile"])
    for p in (1.0e-10, 1.0e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 - 1.0e-6, 1.0 - 1.0e-10):
        _close(inverse(p), boost[p], 1.0e-10)
        _close(cumulative(inverse(p)), p, 1.0e-10)
        _close(shifted_inverse(p), boost_shifted[p], 1.0e-10)
        _close(shifted_cumulative(3.0 + 2.0 * inverse(p)), p, 1.0e-10)
    for p in (0.0, 1.0):
        with pytest.raises(LibraryException):
            inverse(p)
    _close(cumulative(0.0), 0.5, 1.0e-12)
    assert cumulative(-1.0) < 0.5 < cumulative(1.0)
    for sigma in (-1.0, math.nan):
        with pytest.raises(LibraryException):
            MaddockInverseCumulativeNormal(0.0, sigma)
        with pytest.raises(LibraryException):
            MaddockCumulativeNormal(0.0, sigma)


def test_cumulative_normal() -> None:
    cumulative = CumulativeNormalDistribution()
    assert cumulative(-math.inf) == 0.0
    assert cumulative(math.inf) == 1.0
    boost = _by_x(_CASES["boost normal"]["cdf"])
    assert len(boost) == 9
    for x, expected in boost.items():
        if x in (-6.0, -10.0, -20.0):
            # the asymptotic expansion is less accurate than Boost
            _close(cumulative(x), expected, 1.0e-5)
        else:
            assert __import__('tolspy3').under((cumulative(x)), (expected), (1.0e-14), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:172')
    values = [cumulative(x) for x in (-20.0, -10.0, -6.0, -1.0, 0.0, 1.0, 6.0, 10.0, 20.0)]
    assert values == sorted(values)
    assert values[0] >= 0.0
    assert values[-1] <= 1.0

    shifted_density, shifted = NormalDistribution(3.0, 2.0), CumulativeNormalDistribution(3.0, 2.0)
    density = NormalDistribution()
    for x in (1.0, 3.0, 5.0):
        z = (x - 3.0) / 2.0
        _close(shifted_density(x), density(z) / 2.0, 1.0e-12)
        _close(shifted(x), cumulative(z), 1.0e-12)
    for sigma in (0.0, -1.0):
        with pytest.raises(LibraryException):
            NormalDistribution(0.0, sigma)
        with pytest.raises(LibraryException):
            CumulativeNormalDistribution(0.0, sigma)
    for x in (QL_MAX_REAL, -QL_MAX_REAL, math.inf, -math.inf):
        assert density.derivative(x) == 0.0


def test_binomial_distribution() -> None:
    _close(binomial_coefficient_ln(5, 2), math.log(10.0), 1.0e-12)
    assert binomial_coefficient(5, 2) == 10.0
    assert binomial_coefficient(5, 0) == 1.0
    with pytest.raises(LibraryException, match="n<k not allowed"):
        binomial_coefficient_ln(2, 3)

    pmf = BinomialDistribution(0.25, 4)
    _close(pmf(0), 0.75**4, 1.0e-12)
    _close(pmf(2), 6.0 * 0.25**2 * 0.75**2, 1.0e-12)
    assert pmf(5) == 0.0
    zero, one = BinomialDistribution(0.0, 4), BinomialDistribution(1.0, 4)
    assert [zero(0), zero(1), one(3), one(4)] == [1.0, 0.0, 0.0, 1.0]

    cdf = CumulativeBinomialDistribution(0.25, 4)
    _close(cdf(2), pmf(0) + pmf(1) + pmf(2), 1.0e-12)
    assert cdf(4) == 1.0
    assert CumulativeBinomialDistribution(0.0, 4)(0) == 1.0
    assert CumulativeBinomialDistribution(1.0, 4)(3) == 0.0
    for distribution in (BinomialDistribution, CumulativeBinomialDistribution):
        with pytest.raises(LibraryException, match="negative p not allowed"):
            distribution(-0.1, 4)
        with pytest.raises(LibraryException, match=r"p>1\.0 not allowed"):
            distribution(1.1, 4)

    _close(peizer_pratt_method2_inversion(1.0, 5) + peizer_pratt_method2_inversion(-1.0, 5), 1.0, 1.0e-12)
    assert peizer_pratt_method2_inversion(0.0, 5) == 0.5
    with pytest.raises(LibraryException, match="n must be an odd number"):
        peizer_pratt_method2_inversion(0.0, 4)


def test_inverse_cumulative_poisson() -> None:
    inverse = InverseCumulativePoisson(1.0)
    assert inverse(0.0) == 0.0
    assert inverse(1.0) == QL_MAX_REAL
    inverse4 = InverseCumulativePoisson(4.0)
    values = [inverse4(p) for p in (0.1, 0.5, 0.9, 0.99)]
    assert all(a < b for a, b in zip([-1.0, *values], values, strict=False))


def test_poisson_invalid_parameters() -> None:
    for mu in (-1.0, math.nan):
        with pytest.raises(LibraryException, match="mu must be non negative"):
            PoissonDistribution(mu)
    for lambda_ in (0.0, -1.0):
        with pytest.raises(LibraryException, match="lambda must be positive"):
            InverseCumulativePoisson(lambda_)
    for p in (-0.1, 1.1, math.nan):
        with pytest.raises(LibraryException, match=r"only defined on the interval \[0,1\]"):
            InverseCumulativePoisson()(p)


def test_inverse_cumulative_student() -> None:
    small = (1.0e-12, 1.0e-9, 1.0e-6, 1.0e-4, 0.001, 0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 0.999)
    probabilities = (*small, 1.0 - 1.0e-4, 1.0 - 1.0e-6, 1.0 - 1.0e-9, 1.0 - 1.0e-12)
    cauchy, student2 = InverseCumulativeStudent(1), InverseCumulativeStudent(2)
    for p in probabilities:
        expected = 0.0
        if p < 0.5:
            expected = -1.0 / math.tan(math.pi * p)
        elif p > 0.5:
            expected = 1.0 / math.tan(math.pi * (1.0 - p))
        assert __import__('tolspy3').under((cauchy(p)), (expected), (1.0e-10 * max(1.0, abs(expected))), False, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:255')
        expected = (2.0 * p - 1.0) / math.sqrt(2.0 * p * (1.0 - p))
        assert __import__('tolspy3').under((student2(p)), (expected), (1.0e-12 * max(1.0, abs(expected))), False, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:257')

    inverse = InverseCumulativeStudent(4)
    assert inverse(0.0) == _QL_MIN_REAL
    assert inverse(1.0) == QL_MAX_REAL
    for p in (-0.1, 1.1):
        with pytest.raises(LibraryException):
            inverse(p)

    lower = (1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 0.001, 0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 0.999)
    for n in (3, 4, 5, 10, 30, 100):
        inverse, cdf = InverseCumulativeStudent(n), CumulativeStudentDistribution(n)
        previous = _QL_MIN_REAL
        for p in (*lower, 1.0 - 1.0e-4, 1.0 - 1.0e-6, 1.0 - 1.0e-8, 1.0 - 1.0e-10):
            x = inverse(p)
            assert x > previous
            previous = x
            assert __import__('tolspy3').under((cdf(x)), (p), (1.0e-8), False, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:274')
        for p in (1.0e-8, 1.0e-6, 1.0e-4, 0.001, 0.01, 0.10, 0.25):
            low, high = inverse(p), inverse(1.0 - p)
            assert abs(low + high) <= 1.0e-8 * max(1.0, abs(low), abs(high))


def test_student_distribution() -> None:
    cauchy, student = StudentDistribution(1), StudentDistribution(5)
    _close(cauchy(0.0), 1.0 / math.pi, 1.0e-10)
    _close(cauchy(1.0), 0.5 / math.pi, 1.0e-10)
    _close(student(-1.0), student(1.0), 1.0e-12)
    cumulative = CumulativeStudentDistribution(5)
    _close(cumulative(0.0), 0.5, 1.0e-12)
    _close(cumulative(-1.0), 1.0 - cumulative(1.0), 1.0e-12)
    for distribution in (StudentDistribution, CumulativeStudentDistribution):
        with pytest.raises(LibraryException, match="invalid parameter for t-distribution"):
            distribution(0)


def test_bivariate_cumulative_student_invalid_parameters() -> None:
    with pytest.raises(LibraryException, match="degrees of freedom must be positive"):
        BivariateCumulativeStudentDistribution(0, 0.0)
    for rho in (-1.1, 1.1, math.nan, math.inf, -math.inf):
        with pytest.raises(LibraryException, match=r"rho must be in \[-1, 1\]"):
            BivariateCumulativeStudentDistribution(1, rho)


def test_bivariate_cumulative_student_boundary_continuity() -> None:
    n = 5
    univariate = CumulativeStudentDistribution(n)
    positive = BivariateCumulativeStudentDistribution(n, 1.0)
    negative = BivariateCumulativeStudentDistribution(n, -1.0)
    symmetric = BivariateCumulativeStudentDistribution(n, 0.5)
    points = (-2.0, -0.25, 0.0, 1.5)
    for x in points:
        for y in points:
            assert __import__('tolspy3').under((positive(x, y)), (univariate(min(x, y))), (1.0e-10), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:310')
            expected = 0.0 if x < -y else univariate(x) - univariate(-y)
            assert __import__('tolspy3').under((negative(x, y)), (expected), (1.0e-10), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:312')
    assert __import__('tolspy3').under((symmetric(0.75, -1.25)), (symmetric(-1.25, 0.75)), (1.0e-10), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:313')
    e = 1.0e-7
    assert __import__('tolspy3').under((positive(1.0, 1.0 + e)), (positive(1.0, 1.0 - e)), (1.0e-6), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:315')
    assert __import__('tolspy3').under((negative(1.0, -1.0 + e)), (negative(1.0, -1.0 + 2.0 * e)), (1.0e-6), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:316')
    assert __import__('tolspy3').under((negative(1.0, -1.0 - e)), (negative(1.0, -1.0 - 2.0 * e)), (1.0e-6), True, 'pquantlib/tests/math/distributions/test_distributions_cpp_suite.py:317')


def test_cumulative_normal_tail() -> None:
    erf, cumulative = ErrorFunction(), CumulativeNormalDistribution()
    for x in (6.0, 6.5, 7.0, 10.0, 28.0, 100.0):
        assert erf(x) == 1.0
        assert erf(-x) == -1.0
    values = [erf(5.5)] + [erf(5.5 + i * 0.001) for i in range(1, 1001)]
    assert values == sorted(values)
    assert values[-1] <= 1.0
    for z in (8.5, 9.0, 10.0, 20.0, 40.0):
        assert cumulative(z) == 1.0
    values = [cumulative(7.0)] + [cumulative(7.0 + i * 0.001) for i in range(1, 3001)]
    assert values == sorted(values)
    assert values[-1] <= 1.0


def test_cumulative_chi_square_distribution() -> None:
    chi_square = CumulativeChiSquareDistribution(2.0)
    assert chi_square(-1.0) == 0.0
    assert chi_square(0.0) == 0.0
    _close(chi_square(2.0), 1.0 - math.exp(-1.0), 1.0e-5)
    non_central = NonCentralCumulativeChiSquareDistribution(4.0, 1.0)
    assert non_central(0.0) == 0.0
    assert non_central(-1.0) == 0.0


def test_cumulative_gamma_distribution() -> None:
    """``testCumulativeGammaDistribution``, test-suite/functions.cpp:121-143."""
    exponential, shape2 = CumulativeGammaDistribution(1.0), CumulativeGammaDistribution(2.0)
    assert exponential(-1.0) == 0.0
    assert exponential(0.0) == 0.0
    _close(exponential(0.5), 1.0 - math.exp(-0.5), 1.0e-5)
    _close(exponential(2.0), 1.0 - math.exp(-2.0), 1.0e-5)
    _close(shape2(1.0), 1.0 - 2.0 * math.exp(-1.0), 1.0e-5)
    _close(shape2(4.0), 1.0 - 5.0 * math.exp(-4.0), 1.0e-5)
    for a in (0.0, -1.0):
        with pytest.raises(LibraryException, match="invalid parameter for gamma distribution"):
            CumulativeGammaDistribution(a)
    with pytest.raises(LibraryException, match="positive argument required"):
        GammaFunction().log_value(0.0)


# --- the ends of the domains ----------------------------------------------------------------------------------------


def test_inverse_normal_at_the_ends() -> None:
    expected = _CASES["inverse normal"]
    _check(expected["acklam"], InverseCumulativeNormal())
    _check(expected["moro"], MoroInverseCumulativeNormal())
    _check(expected["maddock"], MaddockInverseCumulativeNormal())


def test_normal_far_in_the_tails() -> None:
    expected = _CASES["normal"]
    density, shifted = NormalDistribution(), NormalDistribution(3.0, 2.0)
    _check(expected["density"], density)
    _check(expected["density_derivative"], density.derivative)
    _check(expected["shifted_density_derivative"], shifted.derivative)
    _check(expected["cumulative"], CumulativeNormalDistribution())
    _check(expected["shifted_cumulative"], CumulativeNormalDistribution(3.0, 2.0))
    _check(expected["cumulative_derivative"], CumulativeNormalDistribution().derivative)
    _check(expected["maddock_cumulative"], MaddockCumulativeNormal())


@pytest.mark.parametrize(
    ("name", "distribution"),
    [
        ("density", NormalDistribution),
        ("cumulative", CumulativeNormalDistribution),
        ("acklam", InverseCumulativeNormal),
        ("moro", MoroInverseCumulativeNormal),
        ("maddock", MaddockCumulativeNormal),
        ("maddock_inverse", MaddockInverseCumulativeNormal),
    ],
)
def test_sigma_is_refused_by_the_constructor(name: str, distribution: Callable[[float, float], object]) -> None:
    for sigma, expected in _CASES["sigma"][name]:
        with pytest.raises(LibraryException) as error:
            distribution(0.0, float(sigma))
        assert str(error.value) == expected.removeprefix("error: ")


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("inverse student")])
def test_inverse_student_at_every_method_of_boost(name: str) -> None:
    # a quantile close to zero has the absolute error of the probability, 1e-16
    _check(_CASES[name]["inverse"], InverseCumulativeStudent(int(name.rsplit(maxsplit=1)[-1])), absolute=1.0e-14)


def test_degrees_of_freedom() -> None:
    expected = _CASES["degrees of freedom"]
    _check(expected["density"], lambda n: StudentDistribution(int(n))(0.3))
    _check(expected["cumulative"], lambda n: CumulativeStudentDistribution(int(n))(0.3))
    _check(expected["inverse"], lambda n: InverseCumulativeStudent(int(n))(0.3))
    bivariate = _CASES["bivariate student"]
    _check(bivariate["rho"], lambda rho: BivariateCumulativeStudentDistribution(5, rho)(0.3, -0.2))
    _check_value(lambda: BivariateCumulativeStudentDistribution(0, 0.0)(0.3, -0.2), bivariate["no freedom"])


def test_the_solver_parameters_of_the_inverse_student_are_ignored() -> None:
    with pytest.warns(DeprecationWarning, match="solver parameters are no longer used"):
        inverse = InverseCumulativeStudent(5, 0.1, 1)
    assert inverse(0.01) == InverseCumulativeStudent(5)(0.01)


def test_poisson_at_the_ends() -> None:
    expected = _CASES["poisson"]
    for lambda_, table in expected["inverse"]:
        _check(table, InverseCumulativePoisson(lambda_))
    _check(expected["mu"], lambda mu: PoissonDistribution(mu)(0))
    _check(expected["lambda"], lambda x: InverseCumulativePoisson(x)(0.3))


def test_peizer_pratt_keeps_the_digits_of_small_values() -> None:
    for n, table in _CASES["peizer pratt"]["values"]:
        _check(table, lambda z, n=n: peizer_pratt_method2_inversion(z, n))


def test_binomial_messages() -> None:
    expected = _CASES["binomial"]
    _check(expected["density_p"], lambda p: BinomialDistribution(p, 4)(1))
    _check(expected["cumulative_p"], lambda p: CumulativeBinomialDistribution(p, 4)(1))
    _check_value(lambda: binomial_coefficient_ln(2, 3), expected["coefficient"])
