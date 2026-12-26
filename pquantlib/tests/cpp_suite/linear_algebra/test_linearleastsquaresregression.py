"""Linear least-squares regression.

# C++ parity: test-suite/linearleastsquaresregression.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable

from pquantlib.math.array import Array
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.linear_least_squares_regression import LinearRegression
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng

from ._tools import Failures


def _normals(rng: MersenneTwisterUniformRng, count: int) -> Array:
    """The next numbers of ``PseudoRandom::rng_type``."""
    return InverseCumulativeNormal.standard_values(rng.next_reals(count))


def test_regression() -> None:
    tolerance = 0.05
    nr = 100000
    rng = MersenneTwisterUniformRng(1234)
    v: list[Callable[[float], float]] = [lambda _: 1.0, lambda x: x, lambda x: x * x, math.sin]
    w = [*v, v[2]]
    failures = Failures()
    for k in range(3):
        a: list[float] = _normals(rng, 4).tolist()
        x: list[float] = []
        y: list[float] = []
        for xi, eps in _normals(rng, 2 * nr).reshape(nr, 2).tolist():
            # regression in y = a_1 + a_2*x + a_3*x^2 + a_4*sin(x) + eps
            x.append(xi)
            y.append(a[0] * v[0](xi) + a[1] * v[1](xi) + a[2] * v[2](xi) + a[3] * v[3](xi) + eps)

        m = LinearRegression(x, y, v)
        coefficients, errors = m.coefficients().tolist(), m.standard_errors().tolist()
        for i in range(4):
            failures.expect(errors[i] <= tolerance, "error", k, i, errors[i])
            failures.within(coefficients[i], a[i], 3 * errors[i], "coefficient", k, i)

        m = LinearRegression(x, y, w)
        c, e = m.coefficients().tolist(), m.standard_errors().tolist()
        coefficients = [c[0], c[1], c[2] + c[4], c[3]]
        errors = [e[0], e[1], math.sqrt(e[2] * e[2] + e[4] * e[4]), e[3]]
        for i in range(4):
            failures.within(coefficients[i], a[i], 3 * errors[i], "coefficient with x^2 twice", k, i)
    failures.check()


def test_multi_dim_regression() -> None:
    nr = 100000
    dims = 4
    tolerance = 0.01
    rng = MersenneTwisterUniformRng(1234)

    def item(i: int) -> Callable[[list[float]], float]:
        return lambda a: a[i]

    v: list[Callable[[list[float]], float]] = [lambda _: 1.0, *(item(i) for i in range(dims))]
    coeff: list[float] = _normals(rng, len(v)).tolist()

    x: list[list[float]] = []
    y: list[float] = []
    for row in _normals(rng, nr * (dims + 1)).reshape(nr, dims + 1).tolist():
        xi, eps = row[:dims], row[dims]
        yi = 0.0
        for c, f in zip(coeff, v, strict=True):
            yi += c * f(xi)
        x.append(xi)
        y.append(yi + eps)

    failures = Failures()
    # the second is much simpler
    for name, m in (("basis", LinearRegression(x, y, v)), ("intercept", LinearRegression(x, y, 1.0))):
        for i in range(m.dim()):
            failures.expect(m.standard_errors()[i] <= tolerance, name, "error", i, m.standard_errors()[i])
            failures.within(float(m.coefficients()[i]), coeff[i], 3 * tolerance, name, "coefficient", i)
    failures.check()


def test_1d_linear_regression() -> None:
    # Example taken from the QuantLib-User list, see posting
    # Multiple linear regression/weighted regression, Boris Skorodumov
    x = [2.4, 1.8, 2.5, 3.0, 2.1, 1.2, 2.0, 2.7, 3.6]
    y = [7.8, 5.5, 8.0, 9.0, 6.5, 4.0, 6.3, 8.4, 10.2]
    tolerance = 0.0002
    failures = Failures()
    # the second time with an alternative container type
    for name, m in (("list", LinearRegression(x, y)), ("deque", LinearRegression(deque(x), deque(y)))):
        for i, (coefficient, error) in enumerate(((0.9448, 0.3654), (2.6853, 0.1487))):
            failures.within(float(m.standard_errors()[i]), error, tolerance, name, "error", i)
            failures.within(float(m.coefficients()[i]), coefficient, tolerance, name, "coefficient", i)
    failures.check()
