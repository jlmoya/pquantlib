"""Normal, Poisson, chi-square and bivariate distributions.

# C++ parity: test-suite/distributions.cpp (v1.44.1). The cases that are not here are in
# ``tests/math/distributions/test_distributions_cpp_suite.py``.
"""

from __future__ import annotations

import math

from pquantlib.math.distributions.bivariate_normal_distribution import (
    BivariateCumulativeNormalDistribution,
    BivariateCumulativeNormalDistributionDr78,
    BivariateCumulativeNormalDistributionWe04DP,
)
from pquantlib.math.distributions.bivariate_student_t_distribution import (
    BivariateCumulativeStudentDistribution,
)
from pquantlib.math.distributions.boost_non_central_chi_squared import BoostNonCentralChiSquared
from pquantlib.math.distributions.chi_square_distribution import (
    NonCentralCumulativeChiSquareSankaranApprox,
)
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.distributions.inverse_cumulative_normal import (
    InverseCumulativeNormal,
    MaddockInverseCumulativeNormal,
)
from pquantlib.math.distributions.non_central_chi_square_distribution import (
    NonCentralCumulativeChiSquareDistribution,
)
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.distributions.poisson_distribution import (
    CumulativePoissonDistribution,
    PoissonDistribution,
)
from pquantlib.math.randomnumbers.stochastic_collocation_inv_cdf import StochasticCollocationInvCDF

from ..utilities import norm
from ._tools import Failures

# a, b, rho, result: "Option pricing formulas", E.G. Haug, McGraw-Hill 1998, page 193, a known analytical value and limits
_BIVARIATE: tuple[tuple[float, float, float, float], ...] = (
    (0.0, 0.0, 0.0, 0.250000),
    (0.0, 0.0, -0.5, 0.166667),
    (0.0, 0.0, 0.5, 1.0 / 3),
    (0.0, -0.5, 0.0, 0.154269),
    (0.0, -0.5, -0.5, 0.081660),
    (0.0, -0.5, 0.5, 0.226878),
    (0.0, 0.5, 0.0, 0.345731),
    (0.0, 0.5, -0.5, 0.273122),
    (0.0, 0.5, 0.5, 0.418340),
    (-0.5, 0.0, 0.0, 0.154269),
    (-0.5, 0.0, -0.5, 0.081660),
    (-0.5, 0.0, 0.5, 0.226878),
    (-0.5, -0.5, 0.0, 0.095195),
    (-0.5, -0.5, -0.5, 0.036298),
    (-0.5, -0.5, 0.5, 0.163319),
    (-0.5, 0.5, 0.0, 0.213342),
    (-0.5, 0.5, -0.5, 0.145218),
    (-0.5, 0.5, 0.5, 0.272239),
    (0.5, 0.0, 0.0, 0.345731),
    (0.5, 0.0, -0.5, 0.273122),
    (0.5, 0.0, 0.5, 0.418340),
    (0.5, -0.5, 0.0, 0.213342),
    (0.5, -0.5, -0.5, 0.145218),
    (0.5, -0.5, 0.5, 0.272239),
    (0.5, 0.5, 0.0, 0.478120),
    (0.5, 0.5, -0.5, 0.419223),
    (0.5, 0.5, 0.5, 0.546244),
    (0.0, 0.0, math.sqrt(1 / 2.0), 3.0 / 8),
    (0.0, 30, -1.0, 0.500000),
    (0.0, 30, 0.0, 0.500000),
    (0.0, 30, 1.0, 0.500000),
    (30, 30, -1.0, 1.000000),
    (30, 30, 0.0, 1.000000),
    (30, 30, 1.0, 1.000000),
    (-30, -1.0, -1.0, 0.000000),
    (-30, 0.0, -1.0, 0.000000),
    (-30, 1.0, -1.0, 0.000000),
    (-30, -1.0, 0.0, 0.000000),
    (-30, 0.0, 0.0, 0.000000),
    (-30, 1.0, 0.0, 0.000000),
    (-30, -1.0, 1.0, 0.000000),
    (-30, 0.0, 1.0, 0.000000),
    (-30, 1.0, 1.0, 0.000000),
)

_STUDENT_X = (0.00, 0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00, 6.00, 7.00, 8.00, 9.00, 10.00)
_STUDENT_N = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 60, 90, 120, 150, 300, 600)
# Parts of tables 1 and 2 of the reference paper: rho = 0.5 and rho = -0.5
_STUDENT_POSITIVE = (
    (0.33333, 0.50000, 0.63497, 0.72338, 0.78063, 0.81943, 0.84704, 0.88332, 0.90590, 0.92124, 0.93231, 0.94066, 0.94719, 0.95243),
    (0.33333, 0.52017, 0.68114, 0.78925, 0.85607, 0.89754, 0.92417, 0.95433, 0.96978, 0.97862, 0.98411, 0.98774, 0.99026, 0.99208),
    (0.33333, 0.52818, 0.70018, 0.81702, 0.88720, 0.92812, 0.95238, 0.97667, 0.98712, 0.99222, 0.99497, 0.99657, 0.99756, 0.99821),
    (0.33333, 0.53245, 0.71052, 0.83231, 0.90402, 0.94394, 0.96612, 0.98616, 0.99353, 0.99664, 0.99810, 0.99885, 0.99927, 0.99951),
    (0.33333, 0.53510, 0.71701, 0.84196, 0.91449, 0.95344, 0.97397, 0.99095, 0.99637, 0.99836, 0.99918, 0.99956, 0.99975, 0.99985),
    (0.33333, 0.53689, 0.72146, 0.84862, 0.92163, 0.95972, 0.97893, 0.99365, 0.99779, 0.99913, 0.99962, 0.99982, 0.99990, 0.99995),
    (0.33333, 0.53819, 0.72470, 0.85348, 0.92679, 0.96415, 0.98230, 0.99531, 0.99857, 0.99950, 0.99981, 0.99992, 0.99996, 0.99998),
    (0.33333, 0.53917, 0.72716, 0.85719, 0.93070, 0.96743, 0.98470, 0.99639, 0.99903, 0.99970, 0.99990, 0.99996, 0.99998, 0.99999),
    (0.33333, 0.53994, 0.72909, 0.86011, 0.93375, 0.96995, 0.98650, 0.99713, 0.99931, 0.99981, 0.99994, 0.99998, 0.99999, 1.00000),
    (0.33333, 0.54056, 0.73065, 0.86247, 0.93621, 0.97194, 0.98788, 0.99766, 0.99950, 0.99988, 0.99996, 0.99999, 1.00000, 1.00000),
    (0.33333, 0.54243, 0.73540, 0.86968, 0.94362, 0.97774, 0.99168, 0.99890, 0.99985, 0.99998, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54338, 0.73781, 0.87336, 0.94735, 0.98053, 0.99337, 0.99932, 0.99993, 0.99999, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54395, 0.73927, 0.87560, 0.94959, 0.98216, 0.99430, 0.99952, 0.99996, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54433, 0.74025, 0.87709, 0.95108, 0.98322, 0.99489, 0.99963, 0.99998, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54528, 0.74271, 0.88087, 0.95482, 0.98580, 0.99623, 0.99983, 0.99999, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54560, 0.74354, 0.88215, 0.95607, 0.98663, 0.99664, 0.99987, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54576, 0.74396, 0.88279, 0.95669, 0.98704, 0.99683, 0.99989, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54586, 0.74420, 0.88317, 0.95706, 0.98729, 0.99695, 0.99990, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54605, 0.74470, 0.88394, 0.95781, 0.98777, 0.99717, 0.99992, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.33333, 0.54615, 0.74495, 0.88432, 0.95818, 0.98801, 0.99728, 0.99993, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
)
_STUDENT_NEGATIVE = (
    (0.16667, 0.36554, 0.54022, 0.65333, 0.72582, 0.77465, 0.80928, 0.85466, 0.88284, 0.90196, 0.91575, 0.92616, 0.93429, 0.94081),
    (0.16667, 0.38889, 0.59968, 0.73892, 0.82320, 0.87479, 0.90763, 0.94458, 0.96339, 0.97412, 0.98078, 0.98518, 0.98823, 0.99044),
    (0.16667, 0.39817, 0.62478, 0.77566, 0.86365, 0.91391, 0.94330, 0.97241, 0.98483, 0.99086, 0.99410, 0.99598, 0.99714, 0.99790),
    (0.16667, 0.40313, 0.63863, 0.79605, 0.88547, 0.93396, 0.96043, 0.98400, 0.99256, 0.99614, 0.99782, 0.99868, 0.99916, 0.99944),
    (0.16667, 0.40620, 0.64740, 0.80900, 0.89902, 0.94588, 0.97007, 0.98972, 0.99591, 0.99816, 0.99909, 0.99951, 0.99972, 0.99983),
    (0.16667, 0.40829, 0.65345, 0.81794, 0.90820, 0.95368, 0.97607, 0.99290, 0.99755, 0.99904, 0.99958, 0.99980, 0.99989, 0.99994),
    (0.16667, 0.40980, 0.65788, 0.82449, 0.91482, 0.95914, 0.98010, 0.99482, 0.99844, 0.99946, 0.99979, 0.99991, 0.99996, 0.99998),
    (0.16667, 0.41095, 0.66126, 0.82948, 0.91981, 0.96314, 0.98295, 0.99605, 0.99895, 0.99968, 0.99989, 0.99996, 0.99998, 0.99999),
    (0.16667, 0.41185, 0.66393, 0.83342, 0.92369, 0.96619, 0.98506, 0.99689, 0.99926, 0.99980, 0.99994, 0.99998, 0.99999, 1.00000),
    (0.16667, 0.41257, 0.66608, 0.83661, 0.92681, 0.96859, 0.98667, 0.99748, 0.99946, 0.99987, 0.99996, 0.99999, 1.00000, 1.00000),
    (0.16667, 0.41476, 0.67268, 0.84633, 0.93614, 0.97550, 0.99103, 0.99884, 0.99984, 0.99998, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41586, 0.67605, 0.85129, 0.94078, 0.97877, 0.99292, 0.99930, 0.99993, 0.99999, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41653, 0.67810, 0.85430, 0.94356, 0.98066, 0.99396, 0.99950, 0.99996, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41698, 0.67947, 0.85632, 0.94540, 0.98189, 0.99461, 0.99962, 0.99998, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41810, 0.68294, 0.86141, 0.94998, 0.98483, 0.99607, 0.99982, 0.99999, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41847, 0.68411, 0.86312, 0.95149, 0.98577, 0.99651, 0.99987, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41866, 0.68470, 0.86398, 0.95225, 0.98623, 0.99672, 0.99989, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41877, 0.68505, 0.86449, 0.95270, 0.98650, 0.99684, 0.99990, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41900, 0.68576, 0.86552, 0.95360, 0.98705, 0.99707, 0.99992, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (0.16667, 0.41911, 0.68612, 0.86604, 0.95405, 0.98731, 0.99719, 0.99993, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
)
# n, rho, x, y, result
_STUDENT_CASES: tuple[tuple[int, float, float, float, float], ...] = (
    (2, -1.0, 5.0, 8.0, 0.973491),
    (2, 1.0, -2.0, 8.0, 0.091752),
    (2, 1.0, 5.25, -9.5, 0.005450),
    (3, -0.5, -5.0, -5.0, 0.000220),
    (4, -1.0, -8.0, 7.5, 0.0),
    (4, 0.5, -5.5, 10.0, 0.002655),
    (4, 1.0, -5.0, 6.0, 0.003745),
    (4, 1.0, 6.0, 5.5, 0.997336),
    (5, -0.5, -7.0, -6.25, 0.000004),
    (5, -0.5, 3.75, -7.25, 0.000166),
    (5, -0.5, 7.75, -1.25, 0.133073),
    (6, 0.0, 7.5, 3.25, 0.991149),
    (7, -0.5, -1.0, -8.5, 0.000001),
    (7, -1.0, -4.25, -4.0, 0.0),
    (7, 0.0, 0.5, -2.25, 0.018819),
    (8, -1.0, 8.25, 1.75, 0.940866),
    (8, 0.0, 2.25, 4.75, 0.972105),
    (9, -0.5, -4.0, 8.25, 0.001550),
    (9, -1.0, -1.25, -8.75, 0.0),
    (9, -1.0, 5.75, -6.0, 0.0),
    (9, 0.5, -6.5, -9.5, 0.000001),
    (9, 1.0, -2.0, 9.25, 0.038276),
    (10, -1.0, -0.5, 6.0, 0.313881),
    (10, 0.5, 0.0, 9.25, 0.5),
    (10, 0.5, 6.75, -2.25, 0.024090),
    (10, 1.0, -1.75, -1.0, 0.055341),
    (15, 0.0, -1.25, -4.75, 0.000029),
    (15, 0.0, -2.0, -1.5, 0.003411),
    (15, 0.5, 3.0, -3.25, 0.002691),
    (20, -0.5, 2.0, -1.25, 0.098333),
    (20, -1.0, 3.0, 8.0, 0.996462),
    (20, 0.0, -7.5, 1.5, 0.0),
    (20, 0.5, 1.25, 9.75, 0.887136),
    (25, -1.0, -4.25, 5.0, 0.000111),
    (25, 0.5, 9.5, -1.5, 0.073069),
    (25, 1.0, -6.5, -3.25, 0.0),
    (30, -1.0, -7.75, 10.0, 0.0),
    (30, 1.0, 0.5, 9.5, 0.689638),
    (60, -1.0, -3.5, -8.25, 0.0),
    (60, -1.0, 4.25, 0.75, 0.771869),
    (60, -1.0, 5.75, 3.75, 0.9998),
    (60, 0.5, -4.5, 8.25, 0.000016),
    (60, 1.0, 6.5, -4.0, 0.000088),
    (90, -0.5, -3.75, -2.75, 0.0),
    (90, 0.5, 8.75, -7.0, 0.0),
    (120, 0.0, -3.5, -9.25, 0.0),
    (120, 0.0, -8.25, 5.0, 0.0),
    (120, 1.0, -0.75, 3.75, 0.227361),
    (120, 1.0, -3.5, -8.0, 0.0),
    (150, 0.0, 10.0, -1.75, 0.041082),
    (300, -0.5, -6.0, 3.75, 0.0),
    (300, -0.5, 3.5, -4.5, 0.000004),
    (300, 0.0, 6.5, -5.0, 0.0),
    (600, -0.5, 9.25, 1.5, 0.93293),
    (600, -1.0, -9.25, 1.5, 0.0),
    (600, 0.5, -5.0, 8.0, 0.0),
    (600, 1.0, -2.75, -9.0, 0.0),
    (1000, -0.5, -2.5, 0.25, 0.000589),
    (1000, -0.5, 3.0, 1.0, 0.839842),
    (2000, -1.0, 9.0, -4.75, 0.000001),
    (2000, 0.5, 9.75, 7.25, 1.0),
    (2000, 1.0, 0.75, -9.0, 0.0),
    (5000, -0.5, 9.75, 5.5, 1.0),
    (5000, -1.0, 6.0, 1.0, 0.841321),
    (5000, 1.0, 4.0, -7.75, 0.0),
    (10000, 0.5, 1.5, 6.0, 0.933177),
)


def test_normal() -> None:
    average, sigma = 1.0, 2.0

    def gaussian(x: float) -> float:
        dx = x - average
        return math.exp(-dx * dx / (2.0 * sigma * sigma)) / (sigma * math.sqrt(2 * math.pi))

    def gaussian_derivative(x: float) -> float:
        dx = x - average
        return -dx * math.exp(-dx * dx / (2.0 * sigma * sigma)) / (sigma * sigma * sigma * math.sqrt(2 * math.pi))

    assert InverseCumulativeNormal()(0.5) == 0.0

    normal = NormalDistribution(average, sigma)
    cumulative = CumulativeNormalDistribution(average, sigma)
    inverse = InverseCumulativeNormal(average, sigma)
    maddock = MaddockInverseCumulativeNormal(average, sigma)

    x_min, x_max = average - 6 * sigma, average + 6 * sigma
    n = 100001
    h = (x_max - x_min) / (n - 1)
    x = [x_min + h * i for i in range(n)]
    failures = Failures()
    for name, differences, tolerance in (
        ("density", [gaussian(v) - normal(v) for v in x], 1.0e-16),
        ("inverse of the cumulative", [v - inverse(cumulative(v)) for v in x], 1.0e-7),
        ("Maddock's inverse of the cumulative", [v - maddock(cumulative(v)) for v in x], 1.0e-7),
        ("derivative of the cumulative", [gaussian(v) - cumulative.derivative(v) for v in x], 1.0e-16),
        ("derivative of the density", [gaussian_derivative(v) - normal.derivative(v) for v in x], 1.0e-16),
    ):
        error = norm(differences, h)
        failures.expect(error <= tolerance, name, "norm of the difference", error)
    failures.check()


type _Bivariate = type[BivariateCumulativeNormalDistributionDr78 | BivariateCumulativeNormalDistributionWe04DP]


def _check_bivariate(failures: Failures, distribution: _Bivariate) -> None:
    for a, b, rho, expected in _BIVARIATE:
        value = distribution(rho)(a, b)
        failures.expect(
            abs(value - expected) < 1.0e-6, distribution.__name__, a, b, rho, "tabulated", expected, "result", value
        )


def _check_bivariate_at_zero(failures: Failures, distribution: _Bivariate, tolerance: float) -> None:
    # BVN(0.0,0.0,rho) = 1/4 + arcsin(rho)/(2*M_PI)
    # "Handbook of the Normal Distribution", J.K. Patel & C.B.Read, 2nd Ed, 1996
    for rho in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99999):
        for sign in (-1, 1):
            expected = 0.25 + math.asin(sign * rho) / (2 * math.pi)
            value = distribution(sign * rho)(0.0, 0.0)
            failures.expect(
                abs(value - expected) < tolerance,
                distribution.__name__, "at zero", sign * rho, "expected", expected, "realised", value,
            )  # fmt: skip


def _check_bivariate_tail(failures: Failures, distribution: _Bivariate, step: float) -> None:
    # make sure numerical greeks are sensible, numerical error in
    # the tails can make garbage greeks for partial time barrier
    # option
    x, y = -6.9, 6.9
    bivariate = distribution(-0.999)
    for _ in range(10):
        before = bivariate(x, y)
        y = y + step
        after = bivariate(x, y)
        failures.expect(before <= after, distribution.__name__, "in the tail", step, y, before, after)


def test_bivariate() -> None:
    failures = Failures()
    drezner = BivariateCumulativeNormalDistributionDr78
    _check_bivariate_at_zero(failures, drezner, 1.0e-6)
    _check_bivariate(failures, drezner)
    # due to relative low accuracy of Dr78, it does not pass with a
    # smaller perturbation
    _check_bivariate_tail(failures, drezner, 1.0e-5)

    west = BivariateCumulativeNormalDistributionWe04DP
    _check_bivariate_at_zero(failures, west, 1.0e-15)
    _check_bivariate(failures, west)
    _check_bivariate_tail(failures, west, 1.0e-6)
    _check_bivariate_tail(failures, west, 1.0e-8)
    failures.check()


def _means() -> list[float]:
    return [0.5 * i for i in range(21)]


def test_poisson() -> None:
    failures = Failures()
    for mean in _means():
        pdf = PoissonDistribution(mean)
        log_helper = -mean
        failures.within(pdf(0), math.exp(log_helper), 1.0e-16, mean, 0)
        for i in range(1, 25):
            expected = 0.0
            if mean != 0.0:
                log_helper = log_helper + math.log(mean) - math.log(float(i))
                expected = math.exp(log_helper)
            failures.within(pdf(i), expected, 1.0e-13, mean, i)
    failures.check()


def test_cumulative_poisson() -> None:
    failures = Failures()
    for mean in _means():
        cdf = CumulativePoissonDistribution(mean)
        log_helper = -mean
        expected = math.exp(log_helper)
        failures.within(cdf(0), expected, 1.0e-13, mean, 0)
        for i in range(1, 25):
            if mean == 0.0:
                expected = 1.0
            else:
                log_helper = log_helper + math.log(mean) - math.log(float(i))
                expected += math.exp(log_helper)
            failures.within(cdf(i), expected, 1.0e-12, mean, i)
    failures.check()


def test_bivariate_cumulative_student() -> None:
    failures = Failures()
    for rho, table in ((0.5, _STUDENT_POSITIVE), (-0.5, _STUDENT_NEGATIVE)):
        for n, row in zip(_STUDENT_N, table, strict=True):
            distribution = BivariateCumulativeStudentDistribution(n, rho)
            for x, expected in zip(_STUDENT_X, row, strict=True):
                failures.within(distribution(x, x), expected, 1.0e-5, n, rho, x)

    # a few more random cases
    for n, rho, x, y, expected in _STUDENT_CASES:
        value = BivariateCumulativeStudentDistribution(n, rho)(x, y)
        failures.within(value, expected, 1.0e-6, n, rho, x, y)
    failures.check()


def test_bivariate_cumulative_student_vs_bivariate() -> None:
    n = 10000  # for this value, the distribution should be close to a bivariate normal distribution
    points = [-10 + 0.5 * i for i in range(41)]
    failures = Failures()
    for i in range(9):
        rho = -1.0 + 0.25 * i
        student = BivariateCumulativeStudentDistribution(n, rho)
        normal = BivariateCumulativeNormalDistribution(rho)
        total = 0.0
        for x in points:
            for y in points:
                calculated, expected = student(x, y), normal(x, y)
                failures.within(calculated, expected, 4.0e-5, rho, x, y)
                total += abs(calculated - expected)
        average = total / len(points) ** 2
        failures.expect(average <= 3.0e-6, rho, "average error", average)
    failures.check()


def test_inv_cdf_via_stochastic_collocation() -> None:
    normal_cdf = CumulativeNormalDistribution()
    inv_cdf = BoostNonCentralChiSquared(3.0, 1.0).quantile
    failures = Failures()

    low = StochasticCollocationInvCDF(inv_cdf, 10)
    x = -3.0
    while x < 3.0:
        u = normal_cdf(x)
        failures.within(low(u), low.value(x), 1e-6, "uniform against normal", x)
        failures.within(low.value(x), inv_cdf(u), 1e-2, "low precision", x)
        x += 0.1

    high = StochasticCollocationInvCDF(inv_cdf, 30, 0.9999999)
    x = -4.0
    while x < 4.0:
        u = normal_cdf(x)
        failures.within(high(u), inv_cdf(u), 1e-6, "high precision", x)
        x += 0.1
    failures.check()


def test_sankaran_approximation() -> None:
    failures = Failures()
    for df in (2.0, 2.0, 2.0, 4.0, 4.0):
        for ncp in (1.0, 2.0, 3.0, 1.0, 2.0, 3.0):
            distribution = NonCentralCumulativeChiSquareDistribution(df, ncp)
            sankaran = NonCentralCumulativeChiSquareSankaranApprox(df, ncp)
            x = 0.25
            while x < 10:
                failures.within(sankaran(x), distribution(x), 0.01, df, ncp, x)
                x += 0.1
    failures.check()
