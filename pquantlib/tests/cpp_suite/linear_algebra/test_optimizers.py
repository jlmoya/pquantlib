"""Optimizers: from line searches and Levenberg-Marquardt to L-BFGS-B and differential evolution.

# C++ parity: test-suite/optimizers.cpp (v1.44.1). ``testCMAES`` is in ``tests/math/optimization/test_cmaes.py``,
# the cases of hybrid simulated annealing are in ``tests/experimental/math``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array, dot_product
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.optimization.bfgs import BFGS
from pquantlib.math.optimization.conjugate_gradient import ConjugateGradient
from pquantlib.math.optimization.constraint import (
    BoundaryConstraint,
    NoConstraint,
    NonhomogeneousBoundaryConstraint,
)
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.differential_evolution import (
    Configuration,
    CrossoverType,
    DifferentialEvolution,
    Strategy,
)
from pquantlib.math.optimization.end_criteria import NULL_REAL, EndCriteria, Type
from pquantlib.math.optimization.lbfgsb import LBFGSB
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng

from ...math.optimization._cpp_cost_functions import RosenbrockAnalytic, WeightedQuadratic
from ._tools import Failures


class _OneDimensionalPolynomial(CostFunction):
    def __init__(self, coefficients: list[float]) -> None:
        self._coefficients = coefficients

    def value(self, x: Array) -> float:
        qassert.require(x.size == 1, "independent variable must be 1 dimensional")
        y = 0.0
        for i, coefficient in enumerate(self._coefficients):
            y += coefficient * math.pow(float(x[0]), i)
        return y

    def values(self, x: Array) -> Array:
        return np.array([self.value(x)])


class _OptimizationBasedCostFunction(CostFunction):
    """Calls another optimization inside, in order to test nested optimizations."""

    def value(self, x: Array) -> float:
        return 1.0

    def values(self, x: Array) -> Array:
        problem = Problem(_OneDimensionalPolynomial([1.0, 1.0, 1.0]), NoConstraint(), np.array([100.0]))
        LevenbergMarquardt().minimize(problem, EndCriteria(1000, 100, 1e-5, 1e-5, 1e-5))
        return np.zeros(1)


def _max_difference(a: Array, b: Array) -> float:
    return float(np.max(np.abs(a - b)))


def test() -> None:
    # parabolic function y=a*x^2+b*x+c
    a = b = c = 1.0
    x_expected = np.array([-b / (2.0 * a)])
    y_expected = np.array([-(b * b - 4.0 * a * c) / (4.0 * a)])
    methods: dict[str, OptimizationMethod] = {
        "Simplex": Simplex(0.1),
        "Levenberg Marquardt": LevenbergMarquardt(1.0e-8, 1.0e-8, 1.0e-8),
        "Levenberg Marquardt (cost function's jacobian)": LevenbergMarquardt(1.0e-8, 1.0e-8, 1.0e-8, True),
        "Conjugate Gradient": ConjugateGradient(),
        "BFGS": BFGS(),
        "L-BFGS-B": LBFGSB(),
    }
    problem = Problem(_OneDimensionalPolynomial([c, b, a]), NoConstraint(), np.array([-100.0]))
    end_criteria = EndCriteria(10000, 100, 1e-8, 1e-8, 1e-8)
    failures = Failures()
    for name, method in methods.items():
        problem.set_current_value(np.array([-100.0]))
        reason = method.minimize(problem, end_criteria)
        x = problem.current_value
        y = problem.values(x)
        failures.expect(
            reason not in (Type.None_, Type.MaxIterations, Type.Unknown), name, "did not complete:", reason
        )
        failures.expect(
            _max_difference(x, x_expected) <= end_criteria.root_epsilon
            or _max_difference(y, y_expected) <= end_criteria.function_epsilon,
            name, "x", x, "instead of", x_expected, "and y", y, "instead of", y_expected,
        )  # fmt: skip
    failures.check()


def test_nested_optimization_test() -> None:
    problem = Problem(_OptimizationBasedCostFunction(), NoConstraint(), np.array([0.0]))
    LevenbergMarquardt().minimize(problem, EndCriteria(1000, 100, 1e-5, 1e-5, 1e-5))


class _WeightedQuadraticValueOnly(WeightedQuadratic):
    """Without an analytic gradient, which forces the optimizer to take central differences."""

    gradient = CostFunction.gradient
    value_and_gradient = CostFunction.value_and_gradient


_LBFGSB_END = EndCriteria(1000, 100, 1e-12, 1e-12, 1e-10)


def _projected_gradient_norm(f: CostFunction, x: Array, low: Array, high: Array) -> float:
    """The largest component of the projected gradient, which vanishes at a KKT point of a problem in a box."""
    gradient = np.empty(x.size)
    f.gradient(gradient, x)
    return float(np.max(np.abs(np.minimum(np.maximum(x - gradient, low), high) - x)))


def _array(*values: float) -> Array:
    return np.array(values, dtype=np.float64)


def test_lbfgsb() -> None:
    failures = Failures()

    # Unconstrained Rosenbrock in 2 and 10 dimensions must reach the analytic minimum at 1, as plain (L-)BFGS does.
    for n in (2, 10):
        problem = Problem(RosenbrockAnalytic(), NoConstraint(), np.full(n, -1.0))
        LBFGSB(10, 1e-10, 1e1 * QL_EPSILON).minimize(problem, _LBFGSB_END)
        error = _max_difference(problem.current_value, np.ones(n))
        failures.expect(error <= 1e-4, "unconstrained Rosenbrock", n, "error of x", error)
        failures.expect(problem.function_value <= 1e-8, "unconstrained Rosenbrock", n, problem.function_value)

    center = _array(3.0, -2.0, 0.5)
    f = WeightedQuadratic(center, _array(1.0, 4.0, 0.25))

    # Interior minimum: with wide bounds enclosing the unconstrained
    # optimum the result must equal the unconstrained minimizer.
    problem = Problem(f, NonhomogeneousBoundaryConstraint(np.full(3, -10.0), np.full(3, 10.0)), np.zeros(3))
    LBFGSB(10, 1e-10, 1e1 * QL_EPSILON).minimize(problem, _LBFGSB_END)
    error = _max_difference(problem.current_value, center)
    failures.expect(error <= 1e-6, "interior minimum, error of x", error)

    # Active-bound minimum: the box [0,1]^3 clips the unconstrained
    # optimum (3,-2,0.5), so the solution must sit on the boundary at
    # (1, 0, 0.5) with a vanishing projected gradient.
    low, high = np.zeros(3), np.ones(3)
    problem = Problem(f, NonhomogeneousBoundaryConstraint(low, high), np.full(3, 0.5))
    reason = LBFGSB().minimize(problem, _LBFGSB_END)
    # the operative stop must be the projected-gradient (KKT) test, not
    # the function-reduction fallback
    failures.expect(reason == Type.ZeroGradientNorm, "active bounds, ended with", reason)
    error = _max_difference(problem.current_value, _array(1.0, 0.0, 0.5))
    failures.expect(error <= 1e-7, "active bounds, error of x", error)
    gradient = _projected_gradient_norm(f, problem.current_value, low, high)
    failures.expect(gradient <= 1e-6, "active bounds, projected gradient", gradient)

    # Bound-constrained Rosenbrock: the box [-2,0.5]^2 clips the optimum;
    # SciPy's L-BFGS-B converges to (0.5, 0.25) on the boundary.
    rosenbrock = RosenbrockAnalytic()
    low, high = np.full(2, -2.0), np.full(2, 0.5)
    problem = Problem(rosenbrock, NonhomogeneousBoundaryConstraint(low, high), np.full(2, -1.0))
    LBFGSB(10, 1e-10, 1e1 * QL_EPSILON).minimize(problem, _LBFGSB_END)
    error = _max_difference(problem.current_value, _array(0.5, 0.25))
    failures.expect(error <= 1e-5, "bound-constrained Rosenbrock, error of x", error)
    gradient = _projected_gradient_norm(rosenbrock, problem.current_value, low, high)
    failures.expect(gradient <= 1e-6, "bound-constrained Rosenbrock, projected gradient", gradient)
    failures.check()


def test_lbfgsb_active_bounds() -> None:
    failures = Failures()
    for name, center, weight, start in (
        # The unconstrained optimum (5,5,5) lies outside [0,1]^3, so every coordinate is pinned at its upper
        # bound. Exercises the empty free-set subspace path.
        ("all bounds active", _array(5.0, 5.0, 5.0), _array(1.0, 1.0, 1.0), _array(0.5, 0.5, 0.5)),
        # The disparate weights make the projected-gradient path hit the two upper bounds at different step
        # lengths, so the Cauchy search must traverse more than one breakpoint.
        ("two bounds active", _array(10.0, 10.0), _array(1.0, 100.0), _array(0.9, 0.1)),
        ("one variable", _array(5.0), _array(1.0), _array(0.5)),
    ):
        f = WeightedQuadratic(center, weight)
        low, high = np.zeros(center.size), np.ones(center.size)
        problem = Problem(f, NonhomogeneousBoundaryConstraint(low, high), start)
        LBFGSB(10, 1e-10, 1e1 * QL_EPSILON).minimize(problem, _LBFGSB_END)
        error = _max_difference(problem.current_value, high)
        gradient = _projected_gradient_norm(f, problem.current_value, low, high)
        failures.expect(error <= 1e-8, name, "error of x", error)
        failures.expect(gradient <= 1e-8, name, "projected gradient", gradient)

    # Pinned coordinate (lower == upper): the third variable is frozen
    # at 0.25 while the first two reach their unconstrained optima.
    problem = Problem(
        WeightedQuadratic(_array(3.0, -2.0, 0.5), _array(1.0, 4.0, 0.25)),
        NonhomogeneousBoundaryConstraint(_array(-10.0, -10.0, 0.25), _array(10.0, 10.0, 0.25)),
        np.zeros(3),
    )
    LBFGSB(10, 1e-10, 1e1 * QL_EPSILON).minimize(problem, _LBFGSB_END)
    error = _max_difference(problem.current_value, _array(3.0, -2.0, 0.25))
    failures.expect(error <= 1e-6, "pinned coordinate, error of x", error)
    failures.check()


def test_lbfgsb_coverage() -> None:
    failures = Failures()

    # Limited memory smaller than the dimension: forces eviction of correction pairs and repeated rebuilds of the
    # compact representation while still converging to 1.
    problem = Problem(RosenbrockAnalytic(), NoConstraint(), np.full(20, -1.0))
    LBFGSB(3, 1e-8, 1e1 * QL_EPSILON).minimize(problem, _LBFGSB_END)
    error = _max_difference(problem.current_value, np.ones(20))
    failures.expect(error <= 1e-4, "small memory, error of x", error)
    failures.expect(problem.function_value <= 1e-8, "small memory, value", problem.function_value)

    box = NonhomogeneousBoundaryConstraint(np.zeros(3), np.ones(3))
    weight = _array(1.0, 4.0, 0.25)

    # x0 lies outside the box and must be clipped into [l,u] before optimization; the solution is unaffected.
    problem = Problem(WeightedQuadratic(_array(3.0, -2.0, 0.5), weight), box, np.full(3, 5.0))
    LBFGSB(10, 1e-10, 1e1 * QL_EPSILON).minimize(problem, _LBFGSB_END)
    error = _max_difference(problem.current_value, _array(1.0, 0.0, 0.5))
    failures.expect(error <= 1e-7, "infeasible start, error of x", error)

    # Finite-difference gradient with active bounds. The interior coordinate (0.7) has to move off its
    # starting value, unlike the two clipped coordinates.
    problem = Problem(_WeightedQuadraticValueOnly(_array(3.0, -2.0, 0.7), weight), box, np.full(3, 0.5))
    LBFGSB(10, 1e-6, 1e7 * QL_EPSILON).minimize(problem, _LBFGSB_END)
    error = _max_difference(problem.current_value, _array(1.0, 0.0, 0.7))
    failures.expect(error <= 1e-5, "finite-difference gradient, error of x", error)
    failures.check()


class _Function(CostFunction):
    def __init__(self, f: Callable[[Array], float]) -> None:
        self._f = f

    def value(self, x: Array) -> float:
        return self._f(x)

    def values(self, x: Array) -> Array:
        return np.full(x.size, self.value(x))


def _first_de_jong(x: Array) -> float:
    return dot_product(x, x)


def _second_de_jong(x: Array) -> float:
    x0, x1 = float(x[0]), float(x[1])
    return 100.0 * (x0 * x0 - x1) * (x0 * x0 - x1) + (1.0 - x0) * (1.0 - x0)


def _mod_third_de_jong(x: Array) -> float:
    value = 0.0
    for xi in x.tolist():
        value += math.floor(xi) * math.floor(xi)
    return value


def _mod_fourth_de_jong() -> Callable[[Array], float]:
    rng = MersenneTwisterUniformRng(4711)

    def f(x: Array) -> float:
        value = 0.0
        for i, xi in enumerate(x.tolist()):
            value += (i + 1.0) * math.pow(xi, 4.0) + rng.next_real()
        return value

    return f


def _griewangk(x: Array) -> float:
    values = x.tolist()
    value = 0.0
    for xi in values:
        value += xi * xi / 4000.0
    p = 1.0
    for i, xi in enumerate(values):
        p *= math.cos(xi / math.sqrt(i + 1.0))
    return value - p + 1.0


def test_differential_evolution() -> None:
    # The "ModFourthDeJong" doesn't have a well defined optimum because
    # of its noisy part. It just has to be <= 15 in our example.
    # The concrete value might differ for a different input and
    # different random numbers.
    #
    # The "Griewangk" function is an example where the adaptive
    # version of DifferentialEvolution turns out to be more successful.
    best_member = (
        Configuration()
        .with_stepsize_weight(0.4)
        .with_bounds()
        .with_crossover_probability(0.35)
        .with_population_members(500)
        .with_strategy(Strategy.BestMemberWithJitter)
        .with_crossover_type(CrossoverType.Normal)
        .with_adaptive_crossover()
        .with_seed(3242)
    )
    self_adaptive = (
        Configuration()
        .with_stepsize_weight(1.8)
        .with_bounds()
        .with_crossover_probability(0.9)
        .with_population_members(1000)
        .with_strategy(Strategy.Rand1SelfadaptiveWithRotation)
        .with_crossover_type(CrossoverType.Normal)
        .with_adaptive_crossover()
        .with_seed(3242)
    )
    few = EndCriteria(100, 10, 1e-10, 1e-8, NULL_REAL)
    failures = Failures()
    for name, f, configuration, bound, start, end_criteria, limit in (
        ("FirstDeJong", _first_de_jong, best_member, 10.0, np.full(3, 5.0), few, 1e-8),
        ("SecondDeJong", _second_de_jong, best_member, 10.0, np.full(2, 5.0), few, 1e-8),
        ("ModThirdDeJong", _mod_third_de_jong, best_member, 10.0, np.full(5, 5.0), few, 1e-8),
        (
            "ModFourthDeJong",
            _mod_fourth_de_jong(),
            best_member,
            10.0,
            np.full(30, 5.0),
            EndCriteria(500, 100, 1e-10, 1e-8, NULL_REAL),
            15.0,
        ),
        (
            "Griewangk",
            _griewangk,
            self_adaptive,
            600.0,
            np.full(10, 100.0),
            EndCriteria(1000, 800, 1e-12, 1e-10, NULL_REAL),
            1e-8,
        ),
    ):
        problem = Problem(_Function(f), BoundaryConstraint(-bound, bound), start)
        DifferentialEvolution(configuration).minimize(problem, end_criteria)
        value = problem.function_value
        failures.expect((value if name == "ModFourthDeJong" else abs(value)) <= limit, name, value)
    failures.check()
