"""Solvers on functions that are flat at the guess or everywhere but at the root.

Reference: migration-harness/references/java/math/solvers1d/flat/functions.json
"""

from __future__ import annotations

import math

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
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load

_CASES = {case["name"]: case["expected"] for case in load("java/math/solvers1d/flat/functions")["cases"]}
_SOLVERS: tuple[type[Solver1D], ...] = (
    Bisection,
    Brent,
    FalsePosition,
    FiniteDifferenceNewtonSafe,
    Halley,
    Newton,
    NewtonSafe,
    Ridder,
    Secant,
)


class _Function:
    def __init__(self, kind: int) -> None:
        self._kind = kind

    def __call__(self, x: float) -> float:
        if self._kind == 0:
            return x * x - 2.0
        if self._kind == 1:
            return x * x * x
        if x < 0.75:
            return -1.0
        if self._kind == 2:
            return 1.0
        return 2.0 if x > 0.75 else 0.0

    def derivative(self, x: float) -> float:
        return (2.0 * x, 3.0 * x * x, 0.0, 0.0)[self._kind]

    def second_derivative(self, x: float) -> float:
        return (2.0, 6.0 * x, 0.0, 0.0)[self._kind]


@pytest.mark.parametrize("solver", _SOLVERS)
def test_flat_functions(solver: type[Solver1D], subtests: pytest.Subtests) -> None:
    for case in _CASES[solver.__name__]:
        with subtests.test(**case):
            f = _Function(case["kind"])
            outcome = _solve(solver(), f, case)
            if case["root"] is None:
                assert isinstance(outcome, float)
                assert math.isnan(outcome)
            elif isinstance(outcome, float):
                tolerance.tight(outcome, case["root"])
            else:
                assert outcome == case["root"]


def _solve(solver: Solver1D, f: _Function, case: dict[str, float]) -> float | str:
    try:
        if "step" in case:
            return solver.solve(f, 1.0e-10, case["guess"], case["step"])
        return solver.solve(f, 1.0e-10, case["guess"], -1.0, 3.0)
    except LibraryException as e:
        return e.args[0]
