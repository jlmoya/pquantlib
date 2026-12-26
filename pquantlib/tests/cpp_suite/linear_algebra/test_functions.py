"""Factorials, the gamma function, modified Bessel functions, and ``expm1`` and ``log1p`` of complex numbers.

# C++ parity: test-suite/functions.cpp (v1.44.1). ``testModifiedBesselFunctionsRegressionCases`` and
# ``testWeightedModifiedBesselFunctions`` are in ``tests/math/test_modified_bessel.py``,
# ``testCumulativeGammaDistribution`` is in ``tests/math/distributions/test_distributions_cpp_suite.py``.
"""

from __future__ import annotations

import cmath
import math

import pytest

from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.gamma_function import GammaFunction
from pquantlib.math.expm1 import expm1, log1p
from pquantlib.math.factorial import Factorial
from pquantlib.math.modified_bessel import modified_bessel_i, modified_bessel_k
from pquantlib.testing import tolerance

from ._tools import Failures


def test_factorial() -> None:
    assert Factorial.get(0) == 1.0
    expected = 1.0
    failures = Failures()
    for i in range(1, 171):
        expected *= i
        calculated = Factorial.get(i)
        failures.expect(abs(calculated - expected) / expected <= 1.0e-9, i, calculated, expected)
    failures.check()


def test_gamma_function() -> None:
    assert abs(GammaFunction().log_value(1.0)) <= 1.0e-15
    expected = 0.0
    failures = Failures()
    for i in range(2, 9000):
        expected += math.log(float(i))
        calculated = GammaFunction().log_value(float(i + 1))
        failures.expect(abs(calculated - expected) / expected <= 1.0e-9, i, calculated, expected)
    failures.check()


def test_gamma_values() -> None:
    failures = Failures()
    # reference results are calculated with R
    for x, expected, accuracy in (
        (0.0001, 9999.422883231624, 1e3),
        (1.2, 0.9181687423997607, 1e3),
        (7.3, 1271.4236336639089586, 1e3),
        (-1.1, 9.7148063829028946, 1e3),
        (-4.001, -41.6040228304425312, 1e3),
        (-4.999, -8.347576090315059, 1e3),
        (-19.000001, 8.220610833201313e-12, 1e8),
        (-19.5, 5.811045977502255e-18, 1e3),
        (-21.000001, 1.957288098276488e-14, 1e8),
        (-21.5, 1.318444918321553e-20, 1e6),
    ):
        failures.within(GammaFunction().value(x), expected, accuracy * QL_EPSILON * abs(expected), x)
    failures.check()


def test_modified_bessel_functions() -> None:
    # reference values are computed with R and the additional package Bessel
    # http://cran.r-project.org/web/packages/Bessel
    failures = Failures()
    for nu, x, expected_i, expected_k in (
        (-1.3, 2.0, 1.2079888436539505, 0.1608243636110430),
        (1.3, 2.0, 1.2908192151358788, 0.1608243636110430),
        (0.001, 2.0, 2.2794705965773794, 0.1138938963603362),
        (1.2, 0.5, 0.1768918783499572, 2.1086579232338192),
        (2.3, 0.1, 0.00037954958988425198, 572.096866928290183),
        (-2.3, 1.1, 1.07222017902746969, 1.88152553684107371),
        (-10.0001, 1.1, 13857.7715614282552, 69288858.9474423379),
    ):
        tolerance_i = 5e4 * QL_EPSILON * abs(expected_i)
        tolerance_k = 5e4 * QL_EPSILON * max(abs(expected_k), abs(expected_i))
        failures.within(modified_bessel_i(nu, x), expected_i, tolerance_i, "I", nu, x)
        failures.within(modified_bessel_k(nu, x), expected_k, tolerance_k, "K", nu, x)

    for nu, re, im, i_re, i_im, k_re, k_im in (
        (-1.3, 2.0, 0.0, 1.2079888436539505, 0.0, 0.1608243636110430, 0.0),
        (1.2, 1.5, 0.3, 0.7891550871263575, 0.2721408731632123, 0.275126507673411, -0.1316314405663727),
        (1.2, -1.5, 0.0, -0.6650597524355781, -0.4831941938091643, -0.251112360556051, -2.400130904230102),
        (-11.2, 1.5, 0.3, 12780719.20252659, 16401053.26770633, -34155172.65672453, -43830147.36759921),
        (1.2, -1.5, 2.0, -0.3869803778520574, 0.9756701796853728, -3.111629716783005, 0.6307859871879062),
        (1.2, 0.0, 9.9999, -0.03507838078252647, 0.1079601550451466, -0.05979939995451453, 0.3929814473878203),
        (1.2, 0.0, 10.1, -0.02782046891519293, 0.08562259917678558, -0.02035685034691133, 0.3949834389686676),
        (1.2, 0.0, 12.1, 0.07092110620741207, -0.2182727210128104, 0.3368505862966958, -0.1299038064313366),
        (1.2, 0.0, 14.1, -0.03014378676768797, 0.09277303628303372, -0.237531022649052, -0.2351923034581644),
        (1.2, 0.0, 16.1, -0.03823210284792657, 0.1176663135266562, -0.1091239402448228, 0.2930535651966139),
        (1.2, 0.0, 18.1, 0.05626742394733754, -0.173173324361983, 0.2941636588154642, -0.02023355577954348),
        (1.2, 0.0, 180.1, -0.001230682086826484, 0.003787649998122361, 0.02284509628723454, 0.09055419580980778),
        (1.2, 0.0, 21.0, -0.04746415965014021, 0.1460796627610969, -0.2693825171336859, -0.04830804448126782),
        (1.2, 10.0, 0.0, 2609.784936867044, 0.0, 1.904394919838336e-05, 0.0),
        (1.2, 14.0, 0.0, 122690.4873454286, 0.0, 2.902060692576643e-07, 0.0),
        (1.2, 20.0, 10.0, -37452017.91168936, -13917587.22151363, -3.821534367487143e-10, 4.083211255351664e-10),
        (1.2, 9.0, 9.0, -621.7335051293694, 618.1455736670332, -4.480795479964915e-05, -3.489034389148745e-08),
    ):
        z, expected_i, expected_k = complex(re, im), complex(i_re, i_im), complex(k_re, k_im)
        calculated_i, calculated_k = modified_bessel_i(nu, z), modified_bessel_k(nu, z)
        failures.expect(
            abs(expected_i - calculated_i) <= 5e4 * QL_EPSILON * abs(expected_i),
            "I", nu, z, "calculated", calculated_i, "expected", expected_i,
        )  # fmt: skip
        failures.expect(
            abs(expected_k) <= 1e-4  # do not check small values
            or abs(expected_k - calculated_k) <= 1e6 * QL_EPSILON * abs(expected_k),
            "K", nu, z, "calculated", calculated_k, "expected", expected_k,
        )  # fmt: skip
    failures.check()


def _check_fraction(calculated: complex, expected: complex) -> None:
    """``BOOST_CHECK_CLOSE_FRACTION`` for both parts."""
    percent = 100.0 * max(2.2e-14, 100 * QL_EPSILON)
    failures = Failures()
    failures.close(calculated.real, expected.real, percent, "real")
    failures.close(calculated.imag, expected.imag, percent, "imaginary")
    failures.check()


def test_expm1() -> None:
    z = complex(1.2, 0.5)
    assert abs(cmath.exp(z) - 1.0 - expm1(z)) < 10 * QL_EPSILON
    # scipy reference value
    _check_fraction(expm1(complex(5e-6, 5e-5)), complex(4.998762493771078e-06, 5.000024997979157e-05))


def test_log1p() -> None:
    z = complex(1.2, 0.57)
    assert abs(cmath.log(1.0 + z) - log1p(z)) < 10 * QL_EPSILON
    # scipy reference value
    _check_fraction(log1p(complex(5e-6, 5e-5)), complex(5.0012374875401984e-06, 4.999974995958395e-05))


def test_complex_log1p_at_minus_one() -> None:
    assert log1p(complex(-1.0, 0.0)) == complex(-math.inf, 0.0)


def test_complex_expm1_real_overflow() -> None:
    assert expm1(complex(710.0, 0.0)) == complex(math.inf, 0.0)


@pytest.mark.parametrize(
    ("imag", "expected"),
    [
        (1.0, complex(math.inf, math.inf)),
        (-1.0, complex(math.inf, -math.inf)),
        (2.0, complex(-math.inf, math.inf)),
        (-2.0, complex(-math.inf, -math.inf)),
        (math.pi / 4.0, complex(math.inf, math.inf)),
    ],
)
def test_complex_expm1_overflow_signs(imag: float, expected: complex) -> None:
    assert expm1(complex(710.0, imag)) == expected


def test_complex_expm1_overflow_boundary() -> None:
    limit = 709.782712893384
    value = expm1(complex(limit, 1.0))
    tolerance.tight(value.real, 9.712977460094109e307)
    tolerance.tight(value.imag, 1.5127066125749517e308)
    assert expm1(complex(math.nextafter(limit, math.inf), 1.0)) == complex(math.inf, math.inf)


def test_complex_expm1_overflow_before_modulus() -> None:
    assert expm1(complex(QL_MAX_REAL, QL_MAX_REAL)) == complex(-math.inf, math.inf)


def test_complex_real_axis_preserves_negative_imaginary_zero() -> None:
    for value in (log1p(complex(-1.0, -0.0)), expm1(complex(710.0, -0.0))):
        assert value.imag == 0.0
        assert math.copysign(1.0, value.imag) == -1.0
