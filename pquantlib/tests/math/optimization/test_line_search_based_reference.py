"""ConjugateGradient, SteepestDescent and BFGS with each line search against C++.

The evaluation counts must be the same, so the port has to take the same path and not only end near the same point.

Reference: migration-harness/references/java/math/optimization/linesearchbased.json
Probe:     migration-harness/cpp/probes/java/math/optimization/linesearchbased_probe.cpp
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.math.array import Array
from pquantlib.math.optimization.armijo import ArmijoLineSearch
from pquantlib.math.optimization.bfgs import BFGS
from pquantlib.math.optimization.conjugate_gradient import ConjugateGradient
from pquantlib.math.optimization.constraint import NoConstraint, PositiveConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.goldstein import GoldsteinLineSearch
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.optimization.steepest_descent import SteepestDescent
from pquantlib.testing import reference_reader, tolerance

_CASES: list[dict[str, Any]] = reference_reader.load("java/math/optimization/linesearchbased")["cases"]


class _Parabola(CostFunction):
    """1 + x + x^2, with the default central-difference gradient."""

    def value(self, x: Array) -> float:
        return 1.0 + float(x[0]) + float(x[0]) * float(x[0])

    def values(self, x: Array) -> Array:
        return np.array([self.value(x)])


class _Quadratic(CostFunction):
    """Sum of w[i] (x[i] - c[i])^2."""

    _C = (1.0, -2.0, 3.0)
    _W = (1.0, 4.0, 0.5)

    def value(self, x: Array) -> float:
        f = 0.0
        for c, w, xi in zip(self._C, self._W, x, strict=True):
            d = float(xi) - c
            f += w * d * d
        return f

    def values(self, x: Array) -> Array:
        return np.array([self.value(x)])

    def gradient(self, grad: Array, x: Array) -> None:
        for i, (c, w) in enumerate(zip(self._C, self._W, strict=True)):
            grad[i] = 2.0 * w * (x[i] - c)


class _Rosenbrock(CostFunction):
    def value(self, x: Array) -> float:
        x0, x1 = float(x[0]), float(x[1])
        a = x1 - x0 * x0
        b = 1.0 - x0
        return 100.0 * a * a + b * b

    def values(self, x: Array) -> Array:
        return np.array([self.value(x)])

    def gradient(self, grad: Array, x: Array) -> None:
        x0, x1 = float(x[0]), float(x[1])
        a = x1 - x0 * x0
        grad[0] = -400.0 * x0 * a - 2.0 * (1.0 - x0)
        grad[1] = 200.0 * a


_PROBLEMS: dict[str, type[CostFunction]] = {
    "parabola": _Parabola,
    "quadratic": _Quadratic,
    "rosenbrock": _Rosenbrock,
}


def _method(name: str, search: str) -> OptimizationMethod:
    line_search = {"default": None, "armijo": ArmijoLineSearch(), "goldstein": GoldsteinLineSearch()}[search]
    methods = {"ConjugateGradient": ConjugateGradient, "SteepestDescent": SteepestDescent, "BFGS": BFGS}
    return methods[name](line_search)


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_minimize_matches_cpp(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    name = inputs["problem"]
    cost_function = _PROBLEMS[name.split("_")[0]]()
    constraint = PositiveConstraint() if name == "quadratic_positive" else NoConstraint()
    end_criteria = EndCriteria(inputs["maxIterations"], inputs["maxStationary"], 1e-8, 1e-8, 1e-8)
    method = _method(inputs["method"], inputs["lineSearch"])
    if "firstStart" in inputs:
        # the line search and BFGS keep state from one call to the next
        method.minimize(Problem(cost_function, constraint, np.array(inputs["firstStart"])), end_criteria)
    problem = Problem(cost_function, constraint, np.array(inputs["start"]))
    kind = method.minimize(problem, end_criteria)

    assert int(kind) == expected["endCriteria"]
    assert problem.function_evaluation == expected["functionEvaluation"]
    assert problem.gradient_evaluation == expected["gradientEvaluation"]
    tolerance.tight(problem.function_value, expected["functionValue"], reason="function value")
    tolerance.tight(problem.gradient_norm_value, expected["gradientNormValue"], reason="gradient norm")
    assert problem.current_value.shape[0] == len(expected["x"])
    for i, (x, e) in enumerate(zip(problem.current_value, expected["x"], strict=True)):
        tolerance.tight(float(x), e, reason=f"x[{i}]")
