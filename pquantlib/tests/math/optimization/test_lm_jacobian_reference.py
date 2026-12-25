"""LevenbergMarquardt with and without the Jacobian of the cost function, and that Jacobian, against C++.

Reference: migration-harness/references/java/math/optimization/lm/jacobian.json
Probe:     migration-harness/cpp/probes/java/math/optimization/lm_jacobian_probe.cpp
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.constraint import NoConstraint, PositiveConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.problem import Problem
from pquantlib.testing import reference_reader, tolerance

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/math/optimization/lm/jacobian")["cases"]
}


def _sqrt(x: float) -> float:
    return math.sqrt(x) if x >= 0.0 else math.nan


class _Residuals(CostFunction):
    """The residuals of the probe, with their exact derivatives. Counts the calls it gets."""

    def __init__(self, function: str, analytic: bool) -> None:
        self.function = function
        self.analytic = analytic
        self.value_calls = 0
        self.jacobian_calls = 0

    def values(self, x: Array) -> Array:
        self.value_calls += 1
        a = [float(v) for v in x]
        if self.function == "rosenbrock":
            return np.array([10.0 * (a[1] - a[0] * a[0]), 1.0 - a[0]])
        if self.function == "powell":
            return np.array(
                [
                    a[0] + 10.0 * a[1],
                    math.sqrt(5.0) * (a[2] - a[3]),
                    (a[1] - 2.0 * a[2]) * (a[1] - 2.0 * a[2]),
                    math.sqrt(10.0) * (a[0] - a[3]) * (a[0] - a[3]),
                ]
            )
        r = np.zeros(8)
        for i in range(8):
            t = 0.5 * (i + 1)
            noise = 0.01 * (i % 3 - 1.0)
            if self.function == "rational":
                r[i] = a[0] / (1.0 + a[1] * t) - (3.0 / (1.0 + 0.7 * t) + noise)
            else:
                r[i] = a[0] * t + _sqrt(a[1]) - (0.3 * t + 0.1 + noise)
        return r

    def jacobian(self, jac: Matrix, x: Array) -> None:
        self.jacobian_calls += 1
        if not self.analytic:
            super().jacobian(jac, x)
            return
        a = [float(v) for v in x]
        jac.fill(0.0)
        if self.function == "rosenbrock":
            jac[0, 0] = -20.0 * a[0]
            jac[0, 1] = 10.0
            jac[1, 0] = -1.0
        elif self.function == "powell":
            jac[0, 0] = 1.0
            jac[0, 1] = 10.0
            jac[1, 2] = math.sqrt(5.0)
            jac[1, 3] = -math.sqrt(5.0)
            jac[2, 1] = 2.0 * (a[1] - 2.0 * a[2])
            jac[2, 2] = -4.0 * (a[1] - 2.0 * a[2])
            jac[3, 0] = 2.0 * math.sqrt(10.0) * (a[0] - a[3])
            jac[3, 3] = -2.0 * math.sqrt(10.0) * (a[0] - a[3])
        else:
            for i in range(8):
                t = 0.5 * (i + 1)
                d = 1.0 + a[1] * t
                rational = self.function == "rational"
                jac[i, 0] = 1.0 / d if rational else t
                jac[i, 1] = -a[0] * t / (d * d) if rational else 0.5 / _sqrt(a[1])


def _tight(what: str, actual: Array, expected: list[float]) -> None:
    assert actual.shape == (len(expected),)
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        tolerance.tight(float(a), e, reason=f"{what}[{i}]")


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("minimize/")])
def test_minimize_matches_cpp(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    f = _Residuals(inputs["function"], inputs["jacobian"] == "analytic")
    constraint = PositiveConstraint() if inputs["positive"] else NoConstraint()
    problem = Problem(f, constraint, np.array(inputs["start"]))
    lm = LevenbergMarquardt(1e-8, 1e-10, 1e-10, inputs["jacobian"] != "none")
    kind = lm.minimize(problem, EndCriteria(inputs["max_iterations"], 2, 1e-10, 1e-10, 1e-10))

    assert problem.function_evaluation == expected["evaluations"]
    assert f.value_calls == expected["value_calls"]
    assert f.jacobian_calls == expected["jacobian_calls"]
    assert int(kind) == expected["type"]
    _tight("x", problem.current_value, expected["x"])
    tolerance.tight(problem.function_value, expected["value"], reason="value")


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("jacobian/")])
def test_values_and_jacobian_match_cpp(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    f = _Residuals(inputs["function"], inputs["jacobian"] == "analytic")
    jac = np.zeros((len(expected["values"]), len(inputs["start"])))
    _tight("value", f.values_and_jacobian(jac, np.array(inputs["start"])), expected["values"])
    _tight("derivative", jac.ravel(), expected["matrix"])
