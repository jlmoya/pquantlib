"""One-dimensional solvers.

# C++ parity: test-suite/solvers.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.integrals.integrator import RealFunction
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

from ._tools import Failures


class _F1:
    def __call__(self, x: float) -> float:
        return x * x - 1.0

    def derivative(self, x: float) -> float:
        return 2.0 * x

    def second_derivative(self, x: float) -> float:
        return 2.0


class _F2:
    def __call__(self, x: float) -> float:
        return 1.0 - x * x

    def derivative(self, x: float) -> float:
        return -2.0 * x

    def second_derivative(self, x: float) -> float:
        return -2.0


class _F3:
    def __call__(self, x: float) -> float:
        return math.atan(x - 1)

    def derivative(self, x: float) -> float:
        return 1.0 / (1.0 + (x - 1.0) * (x - 1.0))

    def second_derivative(self, x: float) -> float:
        u = x - 1.0
        return -2 * u / ((1.0 + u * u) * (1.0 + u * u))


class _Probe:
    """Remembers the argument of its last call."""

    def __init__(self, previous: float, offset: float) -> None:
        self.argument = previous
        self._previous = previous
        self._offset = offset

    def __call__(self, x: float) -> float:
        self.argument = x
        return self._previous + self._offset - x * x

    def derivative(self, x: float) -> float:
        return 2.0 * x

    def second_derivative(self, x: float) -> float:
        return 2.0


def _check_root(failures: Failures, solver: Solver1D, f: RealFunction, guess: float, *bracket: float) -> None:
    for accuracy in (1.0e-4, 1.0e-6, 1.0e-8):
        root = solver.solve(f, accuracy, guess, *(bracket or (0.1,)))
        failures.within(root, 1.0, accuracy, type(f).__name__, "guess", guess, "bracket", bracket)


def _check_last_call_with_root(failures: Failures, solver: Solver1D, bracketed: bool, accuracy: float) -> None:
    argument = 0.0
    for x_min, x_max, step, offset, guess in (
        (3.0, 7.0, 0.2, 25.0, 4.5),
        (2.25, 5.75, 0.2, 11.0, 4.5),
        (1.5, 4.5, 0.1, 5.0, 2.5),
        (1.0, 3.0, 0.1, 1.0, 2.5),
    ):
        probe = _Probe(argument, offset)
        if bracketed:
            result = solver.solve(probe, accuracy, guess, x_min, x_max)
        else:
            result = solver.solve(probe, accuracy, guess, step)
        argument = probe.argument
        # the solver should have called the function with the very same value it's returning
        failures.within(argument, result, 2 * QL_EPSILON, "last call, bracketed", bracketed, "offset", offset)


def _check_solver(solver: Solver1D, accuracy: float | None) -> None:
    failures = Failures()
    # increasing and decreasing function, guess on the left and on the right side of the root
    for f in (_F1(), _F2()):
        for guess in (0.5, 1.5):
            _check_root(failures, solver, f, guess)
            _check_root(failures, solver, f, guess, 0.0, 2.0)
    # situation where bisection is used in the finite difference
    # newton solver as the first step and where the initial
    # guess is equal to the next estimate (which causes an infinite
    # derivative if we do not handle this case with special care)
    _check_root(failures, solver, _F3(), 1.00001)
    # check that the last function call is made with the root value
    if accuracy is not None:
        _check_last_call_with_root(failures, solver, False, accuracy)
        _check_last_call_with_root(failures, solver, True, accuracy)
    failures.check()


def test_brent() -> None:
    _check_solver(Brent(), 1.0e-6)


def test_bisection() -> None:
    _check_solver(Bisection(), 1.0e-6)


def test_false_position() -> None:
    _check_solver(FalsePosition(), 1.0e-6)


def test_newton() -> None:
    _check_solver(Newton(), 1.0e-12)


def test_newton_safe() -> None:
    _check_solver(NewtonSafe(), 1.0e-9)


def test_finite_difference_newton_safe() -> None:
    _check_solver(FiniteDifferenceNewtonSafe(), None)


def test_ridder() -> None:
    _check_solver(Ridder(), 1.0e-6)


def test_secant() -> None:
    _check_solver(Secant(), 1.0e-6)


def test_halley() -> None:
    _check_solver(Halley(), 1.0e-6)
