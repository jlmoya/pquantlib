"""Cmaes against C++, and testCMAES of test-suite/optimizers.cpp (v1.44.1).

Reference: migration-harness/references/java/math/optimization/cmaes.json
Probe:     migration-harness/cpp/probes/java/math/optimization/cmaes_probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array, dot_product
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.optimization.cmaes import Cmaes, Configuration
from pquantlib.math.optimization.constraint import BoundaryConstraint, Constraint, NoConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import NULL_REAL, EndCriteria, Type
from pquantlib.math.optimization.problem import Problem
from pquantlib.testing import reference_reader, tolerance

CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/math/optimization/cmaes")["cases"]
}


class _Function(CostFunction):
    def __init__(self, f: Callable[[Array], float]) -> None:
        self._f: Callable[[Array], float] = f

    def value(self, x: Array) -> float:
        return self._f(x)

    def values(self, x: Array) -> Array:
        return np.array([self._f(x)])


def _weighted_quadratic(center: Array, weight: Array) -> _Function:
    pairs = list(zip(center.tolist(), weight.tolist(), strict=True))

    def f(x: Array) -> float:
        value = 0.0
        for xi, (c, w) in zip(x.tolist(), pairs, strict=True):
            value += w * ((xi - c) * (xi - c))
        return value

    return _Function(f)


def _quadratic_form(m: Matrix) -> _Function:
    return _Function(lambda x: dot_product(x, matrix_product(m, x)))


def _rosenbrock(x: Array) -> float:
    values = x.tolist()
    f = 0.0
    for a, b in pairwise(values):
        f += 100.0 * ((b - a * a) * (b - a * a)) + (1.0 - a) * (1.0 - a)
    return f


def _rastrigin(x: Array) -> float:
    f = 10.0 * x.size
    for xi in x.tolist():
        f += xi * xi - 10.0 * math.cos(2.0 * math.pi * xi)
    return f


def _peak(x: Array) -> float:
    square = dot_product(x, x)
    return -math.exp(-1e24 * square) + 1e-3 * square


class _Disc(Constraint):
    """A disc, which has no bounds."""

    def test(self, params: Array) -> bool:
        return dot_product(params, params) <= 0.01


def _rotation(size: int, i: int, j: int, angle: float) -> Matrix:
    m = np.eye(size)
    m[i, i] = m[j, j] = math.cos(angle)
    m[i, j] = -math.sin(angle)
    m[j, i] = math.sin(angle)
    return m


def _rotated(q: Matrix, diagonal: list[float]) -> Matrix:
    return matrix_product(matrix_product(q.T, np.diag(diagonal)), q)


@dataclass(frozen=True)
class _Setup:
    function: _Function
    start: Array
    configuration: Configuration
    end_criteria: EndCriteria
    constraint: Constraint = NoConstraint()  # noqa: RUF009

    def problem(self) -> Problem:
        return Problem(self.function, self.constraint, self.start)


def _end(iterations: int, stationary: int, epsilon: float) -> EndCriteria:
    return EndCriteria(iterations, stationary, epsilon, epsilon, NULL_REAL)


def _setups() -> dict[str, _Setup]:
    setups: dict[str, _Setup] = {}
    for n in (2, 10):
        setups[f"convex {n}"] = _Setup(
            _weighted_quadratic(
                np.array([1.0 + 0.5 * i for i in range(n)]), np.array([math.pow(10.0, 2.0 * i / n) for i in range(n)])
            ),
            np.zeros(n),
            Configuration().with_sigma(1.0).with_seed(42),
            _end(5000, 100, 1e-14),
        )
        rosenbrock = Configuration().with_sigma(0.5).with_seed(123)
        setups[f"rosenbrock {n}"] = _Setup(
            _Function(_rosenbrock),
            np.zeros(n),
            rosenbrock.with_population_size(20) if n >= 10 else rosenbrock,
            _end(20000, 300, 1e-14),
        )
    setups["rastrigin"] = _Setup(
        _Function(_rastrigin),
        np.full(5, 3.0),
        Configuration().with_sigma(4.0).with_population_size(150).with_seed(1),
        _end(2000, 200, 1e-12),
        BoundaryConstraint(-5.12, 5.12),
    )
    q = _rotation(2, 0, 1, 0.7)
    form = Configuration().with_sigma(1.0).with_seed(99)
    start = np.array([2.0, 2.0])
    setups["quadratic form"] = _Setup(_quadratic_form(np.diag([1.0, 30.0])), start, form, _end(5000, 100, 1e-14))
    setups["rotated quadratic form"] = _Setup(
        _quadratic_form(_rotated(q, [1.0, 30.0])), matrix_product(q.T, start), form, _end(5000, 100, 1e-14)
    )
    setups["determinism"] = _Setup(
        _weighted_quadratic(np.array([1.0, -2.0, 0.5]), np.array([1.0, 3.0, 7.0])),
        np.zeros(3),
        Configuration().with_sigma(1.0).with_seed(2024),
        _end(500, 50, 1e-12),
    )
    setups["box"] = _Setup(
        _weighted_quadratic(np.array([3.0, -2.0]), np.ones(2)),
        np.full(2, 0.5),
        Configuration().with_sigma(0.3).with_seed(5),
        _end(3000, 100, 1e-14),
        BoundaryConstraint(0.0, 1.0),
    )
    setups["ill-conditioned"] = _Setup(
        _weighted_quadratic(np.zeros(6), np.array([math.pow(10.0, 12.0 * i / 5.0) for i in range(6)])),
        np.ones(6),
        Configuration().with_sigma(1.0).with_seed(11),
        _end(5000, 200, 1e-16),
    )
    setups["rank-deficient"] = _Setup(
        _weighted_quadratic(np.zeros(5), np.array([1.0, 1.0, 1.0, 1.0, 0.0])),
        np.ones(5),
        Configuration().with_sigma(0.5).with_seed(13),
        _end(5000, 200, 1e-16),
    )
    q = np.eye(4)
    for i, j, angle in ((0, 1, 0.7), (1, 2, 1.1), (2, 3, 0.4), (0, 3, 0.9)):
        q = matrix_product(_rotation(4, i, j, angle), q)
    setups["rotated ill-conditioned"] = _Setup(
        _quadratic_form(_rotated(q, [math.pow(1e12, i / 3.0) for i in range(4)])),
        np.ones(4),
        Configuration().with_sigma(0.5).with_seed(17),
        _end(3000, 500, 1e-18),
    )

    few = _end(200, 30, 1e-12)
    setups["one dimension"] = _Setup(
        _weighted_quadratic(np.array([2.0]), np.array([3.0])),
        np.zeros(1),
        Configuration().with_sigma(1.0).with_seed(3),
        few,
    )
    for population in (2, 3, 7):
        setups[f"population {population}"] = _Setup(
            _weighted_quadratic(np.array([1.0, -1.0]), np.array([1.0, 2.0])),
            np.zeros(2),
            Configuration().with_population_size(population).with_seed(4),
            few,
        )
    setups["far start"] = _Setup(
        _weighted_quadratic(np.zeros(3), np.array([1.0, 2.0, 3.0])),
        np.full(3, 1000.0),
        Configuration().with_sigma(0.1).with_seed(6),
        few,
    )
    setups["bounds of the configuration"] = _Setup(
        _weighted_quadratic(np.array([3.0, -2.0]), np.array([1.0, 4.0])),
        np.zeros(2),
        Configuration()
        .with_sigma(2.0)
        .with_seed(7)
        .with_bounds(np.array([0.0, -1.0]), np.array([2.0, 1.0]))
        .with_initial_mean(np.array([1.0, 0.5])),
        few,
        BoundaryConstraint(-10.0, 10.0),
    )
    setups["disc"] = _Setup(
        _weighted_quadratic(np.array([1.0, 0.0]), np.ones(2)),
        np.zeros(2),
        Configuration().with_sigma(5.0).with_seed(8),
        few,
        _Disc(),
    )
    setups["collapse"] = _Setup(
        _Function(_peak), np.zeros(2), Configuration().with_sigma(1e-11).with_seed(9), _end(3000, 2000, 0.0)
    )
    return setups


SETUPS: Final[dict[str, _Setup]] = _setups()


def runs_of(name: str, generations: int) -> list[tuple[list[float], float, Type, int]]:
    """Two runs of one optimizer, the second with the next random numbers."""
    setup = SETUPS[name]
    end = setup.end_criteria
    limited = EndCriteria(
        generations,
        min(end.max_stationary_state, generations - 1),
        end.root_epsilon,
        end.function_epsilon,
        end.gradient_norm_epsilon,
    )
    optimizer = Cmaes(setup.configuration)
    runs: list[tuple[list[float], float, Type, int]] = []
    for _ in range(2):
        problem = setup.problem()
        reason = optimizer.minimize(problem, limited)
        runs.append((problem.current_value.tolist(), problem.function_value, reason, problem.function_evaluation))
    return runs


# --- the digits of C++ -------------------------------------------------------------------------------------------------


#: The largest difference of a coordinate at the end of a long run when half of the exponentials, logarithms, powers and
#: cosines change in the last bit. Where nothing is given, it is below the tight tolerance.
_MOVES_OF_LONG_RUNS: Final[dict[str, float | None]] = {
    "rosenbrock 10": 2e-12,
    "ill-conditioned": 2e-12,
    "rotated ill-conditioned": 4e-12,
    "far start": 4e-12,
    # The function does not depend on the last coordinate.
    "rank-deficient": None,
    # The function is exactly 0 for many points around the minimum. Which one is taken depends on the order that std::sort
    # gives to equal values. With std::stable_sort in its place C++ has the digits of the port.
    "rastrigin": None,
}
#: In these runs the same change moves the end by some generations.
_NUMBER_OF_GENERATIONS_MOVES: Final = ("rosenbrock 10", "ill-conditioned", "rotated ill-conditioned", "rank-deficient")


@pytest.mark.parametrize("name", SETUPS)
def test_first_generations_match_cpp(name: str) -> None:
    for case in CASES[name][:3]:
        for (x, f, reason, evaluations), expected in zip(
            runs_of(name, case["generations"]), case["runs"], strict=True
        ):
            assert (reason, evaluations) == (expected["end"], expected["evaluations"])
            for calculated, reference in zip(x, expected["x"], strict=True):
                tolerance.tight(calculated, reference)
            if name == "rotated ill-conditioned":
                tolerance.custom(
                    f, expected["f"], abs_tol=1e-14, rel_tol=3e-12, reason="C++ moves by 1.6e-12 with its last bits"
                )
            else:
                tolerance.tight(f, expected["f"])


@pytest.mark.parametrize("name", SETUPS)
def test_long_runs_match_cpp(name: str) -> None:
    case = CASES[name][3]
    for (x, f, reason, evaluations), expected in zip(runs_of(name, case["generations"]), case["runs"], strict=True):
        assert reason == expected["end"]
        tolerance.tight(f, expected["f"])
        if name not in _NUMBER_OF_GENERATIONS_MOVES:
            assert evaluations == expected["evaluations"]
        move = _MOVES_OF_LONG_RUNS.get(name, 0.0)
        if move is None:
            continue
        for calculated, reference in zip(x, expected["x"], strict=True):
            if move == 0.0:
                tolerance.tight(calculated, reference)
            else:
                tolerance.custom(
                    calculated, reference, abs_tol=move, rel_tol=move, reason="C++ moves by that with its last bits"
                )


def _refused() -> dict[str, Callable[[], object]]:
    def minimize(configuration: Configuration, start: Array) -> Type:
        problem = Problem(_Function(_rosenbrock), NoConstraint(), start)
        return Cmaes(configuration.with_seed(1)).minimize(problem, _end(200, 30, 1e-12))

    none = np.zeros(0)
    two = np.zeros(2)
    return {
        "sigma": lambda: Configuration().with_sigma(0.0),
        "no dimension": lambda: minimize(Configuration().with_population_size(1), none),
        "population": lambda: minimize(
            Configuration().with_population_size(1).with_initial_mean(np.zeros(3)), two
        ),
        "initial mean": lambda: minimize(
            Configuration().with_initial_mean(np.zeros(3)).with_bounds(np.zeros(1), np.ones(1)), two
        ),
        "lower bound": lambda: minimize(Configuration().with_bounds(np.zeros(1), np.ones(2)), two),
        "upper bound": lambda: minimize(Configuration().with_bounds(none, np.ones(1)), two),
    }


@pytest.mark.parametrize("name", _refused())
def test_messages_match_cpp(name: str) -> None:
    with pytest.raises(LibraryException) as error:
        _refused()[name]()
    assert str(error.value) == CASES[name]


def test_default_configuration_matches_cpp() -> None:
    expected = CASES["configuration"]
    c = Cmaes().configuration
    assert (c.population_size, c.sigma, c.seed) == (expected["populationSize"], expected["sigma"], expected["seed"])
    assert [c.lower_bound.size, c.upper_bound.size, c.initial_mean.size] == expected["sizes"]


def test_optimizer_keeps_its_own_configuration() -> None:
    mean = np.array([1.0, 2.0])
    configuration = Configuration().with_seed(5).with_initial_mean(mean)
    optimizer = Cmaes(configuration)
    mean[0] = 7.0
    configuration.with_seed(6).initial_mean[1] = 8.0
    assert optimizer.configuration.seed == 5
    assert optimizer.configuration.initial_mean.tolist() == [1.0, 2.0]


def test_start_of_the_problem_is_not_changed() -> None:
    setup = SETUPS["convex 2"]
    problem = setup.problem()
    start = problem.current_value
    Cmaes(setup.configuration).minimize(problem, setup.end_criteria)
    assert start.tolist() == [0.0, 0.0]


# --- testCMAES ---------------------------------------------------------------------------------------------------------


def _solve(name: str) -> tuple[Problem, Type]:
    setup = SETUPS[name]
    problem = setup.problem()
    reason = Cmaes(setup.configuration).minimize(problem, setup.end_criteria)
    return problem, reason


@pytest.mark.parametrize("n", [2, 10])
def test_cmaes_convex(n: int) -> None:
    problem, _ = _solve(f"convex {n}")
    assert problem.function_value <= 1e-8


@pytest.mark.parametrize("n", [2, 10])
def test_cmaes_rosenbrock(n: int) -> None:
    problem, _ = _solve(f"rosenbrock {n}")
    assert problem.function_value <= 1e-8
    assert np.max(np.abs(problem.current_value - 1.0)) <= 1e-4


def test_cmaes_multimodal() -> None:
    problem, _ = _solve("rastrigin")
    assert problem.function_value <= 1e-4


def test_cmaes_rotational_invariance() -> None:
    problem, _ = _solve("quadratic form")
    rotated, _ = _solve("rotated quadratic form")
    assert problem.function_value <= 1e-8
    assert rotated.function_value <= 1e-8
    evaluations = (problem.function_evaluation, rotated.function_evaluation)
    assert max(evaluations) / min(evaluations) <= 2.0


def test_cmaes_determinism() -> None:
    first, _ = _solve("determinism")
    second, _ = _solve("determinism")
    tolerance.exact(first.function_value, second.function_value)


def test_cmaes_box_bounds() -> None:
    problem, _ = _solve("box")
    assert SETUPS["box"].constraint.test(problem.current_value)
    assert np.max(np.abs(problem.current_value - np.array([1.0, 0.0]))) <= 1e-5


@pytest.mark.parametrize("name", ["ill-conditioned", "rotated ill-conditioned"])
def test_cmaes_ill_conditioned(name: str) -> None:
    problem, _ = _solve(name)
    assert problem.function_value <= 1e-8


def test_cmaes_rank_deficient() -> None:
    problem, reason = _solve("rank-deficient")
    assert problem.function_value <= 1e-8
    assert reason != Type.None_
