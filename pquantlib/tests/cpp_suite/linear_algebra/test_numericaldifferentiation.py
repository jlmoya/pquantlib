"""Derivatives from the values of a function on regular and irregular grids.

# C++ parity: test-suite/numericaldifferentiation.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from pquantlib.math.array import Array
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.factorial import Factorial
from pquantlib.math.matrix import Matrix, inverse, matrix_product
from pquantlib.methods.finitedifferences.operators.numerical_differentiation import (
    NumericalDifferentiation,
    Scheme,
)

from ._tools import Failures


def _is_the_same(a: float, b: float) -> bool:
    eps = 500 * QL_EPSILON
    if abs(b) < QL_EPSILON:
        return abs(a) < eps
    return abs((a - b) / b) < eps


def _check_same(calculated: Array, expected: Sequence[float] | Array) -> None:
    values = calculated.tolist()
    same = [_is_the_same(a, b) for a, b in zip(values, expected, strict=True)]
    assert all(same), f"calculated {values}, expected {expected}"


def _weights(order: int, step_size: float, steps: int, scheme: Scheme) -> Array:
    return NumericalDifferentiation.from_scheme(None, order, step_size, steps, scheme).weights()


def _offsets(order: int, step_size: float, steps: int, scheme: Scheme) -> Array:
    return NumericalDifferentiation.from_scheme(None, order, step_size, steps, scheme).offsets()


# The expected weights: http://en.wikipedia.org/wiki/Finite_difference_coefficient


def test_tabulated_central_scheme() -> None:
    central = Scheme.Central
    _check_same(_weights(1, 1.0, 3, central), [-0.5, 0.0, 0.5])
    _check_same(_weights(1, 0.5, 3, central), [-1.0, 0.0, 1.0])
    _check_same(
        _weights(1, 0.25, 7, central),
        [-4 / 60.0, 12 / 20.0, -12 / 4.0, 0.0, 12 / 4.0, -12 / 20.0, 4 / 60.0],
    )
    _check_same(
        _weights(4, math.pow(0.5, 0.25), 9, central),
        [
            14 / 240.0,
            -4 / 5.0,
            338 / 60.0,
            -244 / 15.0,
            182 / 8.0,
            -244 / 15.0,
            338 / 60.0,
            -4 / 5.0,
            14 / 240.0,
        ],
    )
    _check_same(_offsets(1, 0.5, 7, central), [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])


def test_tabulated_backward_scheme() -> None:
    backward = Scheme.Backward
    _check_same(_weights(1, 1.0, 2, backward), [1.0, -1.0])
    _check_same(_weights(2, 2.0, 4, backward), [2 / 4.0, -5 / 4.0, 4 / 4.0, -1.0 / 4.0])
    _check_same(_weights(4, 1.0, 6, backward), [3.0, -14.0, 26.0, -24.0, 11.0, -2.0])
    _check_same(_offsets(2, 0.5, 4, backward), [0.0, -0.5, -1.0, -1.5])


def test_tabulated_forward_scheme() -> None:
    forward = Scheme.Forward
    _check_same(_weights(1, 1.0, 2, forward), [-1.0, 1.0])
    _check_same(_weights(1, 0.5, 3, forward), [-6 / 2.0, 4.0, -2 / 2.0])
    _check_same(
        _weights(1, 0.5, 7, forward), [-98 / 20.0, 12.0, -30 / 2.0, 40 / 3.0, -30 / 4.0, 12 / 5.0, -2 / 6.0]
    )
    _check_same(_offsets(2, 0.5, 4, forward), [0.0, 0.5, 1.0, 1.5])


def test_irregular_scheme_first_order() -> None:
    h1, h2 = 5e-7, 3e-6
    alpha = -h2 / (h1 * (h1 + h2))
    gamma = h1 / (h2 * (h1 + h2))
    beta = -alpha - gamma
    _check_same(NumericalDifferentiation(None, 1, [-h1, 0.0, h2]).weights(), [alpha, beta, gamma])


def test_irregular_scheme_second_order() -> None:
    h1, h2 = 2e-7, 8e-8
    alpha = 2 / (h1 * (h1 + h2))
    gamma = 2 / (h2 * (h1 + h2))
    beta = -alpha - gamma
    _check_same(NumericalDifferentiation(None, 2, [-h1, 0.0, h2]).weights(), [alpha, beta, gamma])


def test_derivatives_of_sine_function() -> None:
    offsets = [-0.01, -0.02, 0.03, 0.014, 0.041]
    irregular = NumericalDifferentiation(math.sin, 3, offsets)
    _check_same(irregular.offsets(), offsets)

    def scheme(order: int, step_size: float, steps: int, scheme: Scheme) -> NumericalDifferentiation:
        return NumericalDifferentiation.from_scheme(math.sin, order, step_size, steps, scheme)

    h = math.sqrt(QL_EPSILON)
    cases: tuple[tuple[str, NumericalDifferentiation, Callable[[float], float], float], ...] = (
        ("central first", scheme(1, h, 3, Scheme.Central), math.cos, 1e-8),
        ("backward first", scheme(1, h, 3, Scheme.Backward), math.cos, 1e-6),
        ("forward first", scheme(1, h, 3, Scheme.Forward), math.cos, 1e-6),
        ("central 4th", scheme(4, 1e-2, 7, Scheme.Central), math.sin, 1e-4),
        ("backward 4th", scheme(4, 1e-2, 7, Scheme.Backward), math.sin, 1e-4),
        ("forward 4th", scheme(4, 1e-2, 7, Scheme.Forward), math.sin, 1e-4),
        ("irregular 3rd", irregular, lambda x: -math.cos(x), 5e-5),
    )
    failures = Failures()
    for name, derivative, expected, tolerance in cases:
        x = 0.0
        while x < 5.0:
            failures.within(derivative(x), expected(x), tolerance, name, x)
            x += 0.1
    failures.check()


def _vandermonde_coefficients(order: int, x: float, grid_points: Array) -> Array:
    q = (grid_points - x).tolist()
    n = len(q)
    m: Matrix = np.ones((n, n))
    for i in range(1, n):
        factorial = Factorial.get(i)
        for j in range(n):
            m[i, j] = math.pow(q[j], i) / factorial
    b: Array = np.zeros(n)
    b[order] = 1.0
    return matrix_product(inverse(m), b)


def test_coefficient_based_on_vandermonde() -> None:
    x = 0.3902842  # strange points
    for order in range(5):
        for n in range(order + 1, order + 3):
            grid_points = np.array([math.sin(float(i)) + math.cos(float(i)) for i in range(n)])
            derivative = NumericalDifferentiation(None, order, grid_points - x)
            _check_same(grid_points, derivative.offsets() + x)
            _check_same(_vandermonde_coefficients(order, x, grid_points), derivative.weights())
