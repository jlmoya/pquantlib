"""Ordinary differential equations by Runge-Kutta, and the matrix exponential that is built on it.

# C++ parity: test-suite/ode.cpp (v1.44.1).
"""

from __future__ import annotations

import cmath
import math

import numpy as np

from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.matrixutilities.expm import expm
from pquantlib.math.ode.adaptive_runge_kutta import AdaptiveRungeKutta

from ._tools import Failures, norm


def _rotation(_: float, y: complex) -> complex:
    return 1j * y


def test_adaptive_runge_kutta() -> None:
    rk_real = AdaptiveRungeKutta(1e-12, 1e-4, 0.0)
    rk_complex = AdaptiveRungeKutta(1e-12, 1e-4, 0.0)
    failures = Failures()

    y1 = 1.0
    y2: complex = 1j
    y3 = [0.0, 1.0]
    y4: list[complex] = [1.0 + 0.0j, 1j]
    x = 0.0
    while x < 5.0:
        # f'=f, f(0)=1
        failures.expect(abs(math.exp(x) - y1) <= 5e-10, "ode #1", x, math.exp(x), y1)
        # f'=f, f(0)=i
        exact = cmath.exp(1j * x) * 1j
        failures.expect(abs(exact - y2) <= 2e-12, "ode #2", x, exact, y2)
        # f''=-f, f(0)=0, f'(0)=1
        failures.expect(abs(math.sin(x) - y3[0]) <= 2e-12, "ode #3", x, math.sin(x), y3[0])
        # f''=-f, f(0)=1, f'(0)=i
        exact = cmath.exp(1j * x)
        failures.expect(abs(exact - y4[0]) <= 2e-12, "ode #4", x, exact, y4[0])
        x += 0.01
        y1 = rk_real.solve_1d(lambda _, y: y, 1.0, 0.0, x)
        y2 = rk_complex.solve_1d(_rotation, 1j, 0.0, x)
        y3 = rk_real.solve(lambda _, y: [y[1], -y[0]], [0.0, 1.0], 0.0, x)
        y4 = rk_complex.solve(lambda _, y: [y[1], -y[0]], [1.0 + 0.0j, 1j], 0.0, x)
    failures.check()


def test_matrix_exponential() -> None:
    # Reference results are taken from
    # http://www.millersville.edu/~bikenaga/linear-algebra/matrix-exponential/matrix-exponential.html
    m = np.array([[5.0, -6.0, -6.0], [-1.0, 4.0, 2.0], [3.0, -6.0, -4.0]])
    tolerance = 1e-12
    failures = Failures()
    t = 0.01
    while t < 11:
        e1, e2 = math.exp(t), math.exp(2 * t)
        expected = np.array(
            [
                [-3 * e1 + 4 * e2, 6 * e1 - 6 * e2, 6 * e1 - 6 * e2],
                [e1 - e2, -2 * e1 + 3 * e2, -2 * e1 + 2 * e2],
                [-3 * e1 + 3 * e2, 6 * e1 - 6 * e2, 6 * e1 - 5 * e2],
            ]
        )
        for name, calculated in (("t", expm(m, t, tolerance)), ("-t", expm(-1 * m, -t, tolerance))):
            difference = norm(calculated - expected) / norm(expected)
            failures.expect(difference <= 100 * tolerance, name, t, "relative norm of the difference", difference)
        t += t
    failures.check()


def test_matrix_exponential_of_zero() -> None:
    calculated = expm(np.zeros((3, 3)), 1.0)
    assert np.max(np.abs(calculated - np.eye(3))) <= 100 * QL_EPSILON
