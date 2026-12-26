"""Roots and evaluations of every 1-D solver against C++.

Reference: migration-harness/references/java/math/solvers1d/solvers.json
Probe:     migration-harness/cpp/probes/java/math/solvers1d/solvers_probe.cpp
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.solvers1d.bisection import Bisection
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.math.solvers1d.false_position import FalsePosition
from pquantlib.math.solvers1d.finite_difference_newton_safe import FiniteDifferenceNewtonSafe
from pquantlib.math.solvers1d.halley import Halley
from pquantlib.math.solvers1d.newton import Newton
from pquantlib.math.solvers1d.newton_safe import NewtonSafe
from pquantlib.math.solvers1d.ridder import Ridder
from pquantlib.math.solvers1d.secant import Secant
from pquantlib.math.solvers1d.solver_1d import Solver1D
from pquantlib.testing import reference_reader

_CASES: list[dict[str, Any]] = reference_reader.load("java/math/solvers1d/solvers")["cases"]
_SOLVERS: dict[str, type[Solver1D]] = {
    c.__name__: c
    for c in (Bisection, Brent, FalsePosition, FiniteDifferenceNewtonSafe, Halley, Newton, NewtonSafe, Ridder, Secant)
}


class _Parabola:
    """scale (x - root) (x + other), which counts its evaluations."""

    def __init__(self, scale: float, root: float, other: float) -> None:
        self.scale = scale
        self.root = root
        self.other = other
        self.evaluations = 0
        self.last = 0.0

    def __call__(self, x: float, /) -> float:
        self.evaluations += 1
        self.last = x
        return self.scale * ((x - self.root) * (x + self.other))

    def derivative(self, x: float) -> float:
        return self.scale * ((x - self.root) + (x + self.other))

    def second_derivative(self, x: float) -> float:
        return self.scale * 2.0


def _close(actual: float, expected: float) -> bool:
    return __import__('tolspy3').under((actual), (expected), (max(1.0e-12 * abs(expected), 1.0e-14)), False, 'pquantlib/tests/math/solvers1d/test_solvers_reference.py:56')


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_solver_matches_cpp(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    different: list[str] = []
    for run in case["expected"]["results"]:
        f = _Parabola(inputs["scale"], inputs["root"], inputs["other"])
        solver = _SOLVERS[case["name"].split("/")[0]]()
        solver.set_max_evaluations(inputs["max_evaluations"])
        limits = (inputs["x_min"], inputs["x_max"]) if run["bracketed"] else (inputs["step"],)
        root: float | None = None
        try:
            root = solver.solve(f, run["accuracy"], run["guess"], *limits)
        except LibraryException as e:
            if not run["error"]:
                different.append(str(e))
        same_root = root is None if run["error"] else root is not None and _close(root, run["root"])
        if not (same_root and f.evaluations == run["evaluations"] and _close(f.last, run["last"])):
            different.append(f"root {root} after {f.evaluations} evaluations, the last at {f.last}, C++ {run}")
    assert len(case["expected"]["results"]) == 8
    assert not different, "\n".join(different)
