"""Cost functions of the v143_math_levenbergmarquardt C++ probe.

Twin of ``class Residuals`` in
``migration-harness/cpp/probes/v143_math_levenbergmarquardt/probe.cpp``. Keep the
arithmetic in the order of the probe: the tests compare evaluation counts and
last digits.
"""

from __future__ import annotations

import math

import numpy as np

from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.cost_function import CostFunction


class Residuals(CostFunction):
    """Residuals and, if asked for, their derivatives; counts the calls it gets."""

    def __init__(self, function: str, analytic: bool) -> None:
        self._function = function
        self._analytic = analytic
        self.value_calls = 0
        self.jacobian_calls = 0

    def values(self, x: Array) -> Array:
        self.value_calls += 1
        return np.array(self._residuals([float(v) for v in x]), dtype=np.float64)

    def _residuals(self, x: list[float]) -> list[float]:
        match self._function:
            case "rosenbrock" | "gap":
                return [10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]
            case "powell":
                return [
                    x[0] + 10.0 * x[1],
                    math.sqrt(5.0) * (x[2] - x[3]),
                    (x[1] - 2.0 * x[2]) * (x[1] - 2.0 * x[2]),
                    math.sqrt(10.0) * (x[0] - x[3]) * (x[0] - x[3]),
                ]
            case "sum":
                return [x[0] + x[1] - 1.0, 2.0 * (x[0] + x[1]) - 3.0, (x[0] + x[1]) * (x[0] + x[1])]
            case "constant":
                return [1.0, 2.0]
            case "offset":
                return [x[0] - 0.1, x[0] - 0.2, x[0] - 0.7, 4.0]
            case "misled":
                return [1.0 + 1000.0 * (x[0] - 3.0), 0.5]
            case "short":
                return [x[0] - 1.0]
            case "quintic":
                return [_quintic(x, i) for i in range(60)]
            case "rational":
                return [
                    x[0] / (1.0 + x[1] * t) - (3.0 / (1.0 + 0.7 * t) + 0.01 * (i % 3 - 1.0))
                    for i, t in enumerate(_TIMES)
                ]
            case "root":
                root = math.sqrt(x[1]) if x[1] >= 0.0 else math.nan
                return [
                    x[0] * t + root - (0.3 * t + 0.1 + 0.01 * (i % 3 - 1.0)) for i, t in enumerate(_TIMES)
                ]
            case _:
                raise AssertionError(self._function)

    def jacobian(self, jac: Matrix, x: Array) -> None:
        self.jacobian_calls += 1
        if not self._analytic:
            super().jacobian(jac, x)
            return
        jac[:] = self._derivatives([float(v) for v in x])

    def _derivatives(self, x: list[float]) -> list[list[float]]:
        match self._function:
            case "gap" if -1.0 < x[0] < 0.0:
                return [[math.nan, math.nan], [math.nan, math.nan]]
            case "rosenbrock" | "gap":
                return [[-20.0 * x[0], 10.0], [-1.0, 0.0]]
            case "powell":
                root = math.sqrt(10.0)
                return [
                    [1.0, 10.0, 0.0, 0.0],
                    [0.0, 0.0, math.sqrt(5.0), -math.sqrt(5.0)],
                    [0.0, 2.0 * (x[1] - 2.0 * x[2]), -4.0 * (x[1] - 2.0 * x[2]), 0.0],
                    [2.0 * root * (x[0] - x[3]), 0.0, 0.0, -2.0 * root * (x[0] - x[3])],
                ]
            case "offset":
                return [[1.0], [1.0], [1.0], [0.0]]
            case "misled":
                return [[-1000.0], [0.0]]
            case "rational":
                return [
                    [1.0 / (1.0 + x[1] * t), -x[0] * t / ((1.0 + x[1] * t) * (1.0 + x[1] * t))]
                    for t in _TIMES
                ]
            case "root":
                slope = 0.5 / math.sqrt(x[1]) if x[1] > 0.0 else math.inf if x[1] == 0.0 else math.nan
                return [[t, slope] for t in _TIMES]
            case _:
                raise AssertionError(self._function)


_TIMES = [0.5 * (i + 1) for i in range(8)]


def _quintic(x: list[float], i: int) -> float:
    t = i / 20.0
    return x[0] + t * (x[1] + t * (x[2] + t * (x[3] + t * x[4]))) - (
        1.0 / (1.0 + t) + 0.01 * (i % 7 - 3.0)
    )
