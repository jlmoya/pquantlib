"""An optimization inside the cost function of another one, against C++.

Reference: migration-harness/references/java/math/optimization/nested/optimization.json
Probe:     migration-harness/cpp/probes/java/math/optimization/nested_optimization_probe.cpp
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pquantlib.math.array import Array
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.problem import Problem
from pquantlib.testing import reference_reader, tolerance


def _outcome(cost_function: CostFunction, start: float) -> dict[str, Any]:
    problem = Problem(cost_function, NoConstraint(), np.array([start]))
    kind = LevenbergMarquardt().minimize(problem, EndCriteria(1000, 100, 1e-5, 1e-5, 1e-5))
    return {
        "end_criteria": kind.name,
        "x": float(problem.current_value[0]),
        "function_value": problem.function_value,
        "function_evaluations": problem.function_evaluation,
        "gradient_evaluations": problem.gradient_evaluation,
    }


class _Polynomial(CostFunction):
    def value(self, x: Array) -> float:
        return sum(float(x[0]) ** i for i in range(3))

    def values(self, x: Array) -> Array:
        return np.array([self.value(x)])


class _Nesting(CostFunction):
    def __init__(self) -> None:
        self.inner: list[dict[str, Any]] = []

    def value(self, x: Array) -> float:
        return 1.0

    def values(self, x: Array) -> Array:
        self.inner.append(_outcome(_Polynomial(), 100.0))
        return np.zeros(1)


def _same(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert set(actual) == set(expected)
    for key, e in expected.items():
        if isinstance(e, float):
            tolerance.tight(actual[key], e, reason=key)
        else:
            assert actual[key] == e, key


def test_nested_optimization_matches_cpp() -> None:
    (case,) = reference_reader.load("java/math/optimization/nested/optimization")["cases"]
    nesting = _Nesting()
    outer = _outcome(nesting, 0.0)
    _same(outer, case["expected"]["outer"])
    assert len(nesting.inner) == len(case["expected"]["inner"])
    for actual, expected in zip(nesting.inner, case["expected"]["inner"], strict=True):
        _same(actual, expected)
