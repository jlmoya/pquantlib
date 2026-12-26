"""Differential Evolution global optimizer.

# C++ parity: ql/math/optimization/differentialevolution.{hpp,cpp} (v1.43).

Price & Storn (1997), *Differential Evolution - A Simple and Efficient
Heuristic for Global Optimization over Continuous Spaces*, Journal of
Global Optimization 11, 341-359. Seven mutation strategies and three
crossover types.

The method is stochastic, but every draw comes from QuantLib's own
``MersenneTwisterUniformRng`` seeded from ``Configuration.seed``, so a
faithful port is exactly reproducible. Three things must line up for
that to hold, and each is a place a re-implementation drifts:

1. **The number and ORDER of RNG draws.** ``randomize`` is a
   Fisher-Yates shuffle running ``i = n-1 .. 1`` and drawing
   ``next_int32() % (i+1)``; each strategy calls it a fixed number of
   times before touching ``next_real()``. Getting the count right but
   the order wrong desynchronises the whole stream.
2. **The bounds mirror.** When ``apply_bounds`` is set, an out-of-range
   coordinate is not clipped: it is reflected towards the corresponding
   member of the "mirror population" by a fresh uniform draw
   (differentialevolution.cpp:282-295) — another RNG consumer.
3. **The cost bookkeeping.** The initial population is priced through
   ``Problem.cost_function.value`` (which does NOT move the evaluation
   counter) while every later generation is priced through
   ``Problem.value`` (which does). A non-finite cost, or a raised
   ``LibraryException``, becomes ``QL_MAX_REAL``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import MutableSequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.ieee import divide, power
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.end_criteria import Type
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng

if TYPE_CHECKING:
    from pquantlib.math.optimization.end_criteria import EndCriteria
    from pquantlib.math.optimization.problem import Problem


class Strategy(IntEnum):
    """Mutant-population construction strategy.

    # C++ parity: ``DifferentialEvolution::Strategy`` in
    # ql/math/optimization/differentialevolution.hpp:61-69 (v1.43).
    """

    Rand1Standard = 0
    BestMemberWithJitter = 1
    CurrentToBest2Diffs = 2
    Rand1DiffWithPerVectorDither = 3
    Rand1DiffWithDither = 4
    EitherOrWithOptimalRecombination = 5
    Rand1SelfadaptiveWithRotation = 6


class CrossoverType(IntEnum):
    """Crossover-probability transform.

    # C++ parity: ``DifferentialEvolution::CrossoverType`` in
    # ql/math/optimization/differentialevolution.hpp:70-74 (v1.43).
    """

    Normal = 0
    Binomial = 1
    Exponential = 2


@dataclass(slots=True)
class Candidate:
    """One population member: a parameter vector and its cost.

    # C++ parity: ``DifferentialEvolution::Candidate`` in
    # ql/math/optimization/differentialevolution.hpp:76-80 (v1.43).
    """

    values: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    cost: float = 0.0

    @staticmethod
    def of_size(size: int) -> Candidate:
        """Zero-filled candidate of the given dimension.

        # C++ parity: ``Candidate(Size size = 0) : values(size, 0.0) {}``.
        """
        return Candidate(values=np.zeros(size, dtype=np.float64), cost=0.0)

    def copy(self) -> Candidate:
        """Deep copy — C++ copies ``Candidate`` by value throughout."""
        return Candidate(values=self.values.astype(np.float64, copy=True), cost=self.cost)


@dataclass(slots=True)
class Configuration:
    """Tuning knobs for :class:`DifferentialEvolution`.

    # C++ parity: ``DifferentialEvolution::Configuration`` in
    # ql/math/optimization/differentialevolution.hpp:82-160 (v1.43).

    The ``with_*`` methods mirror the C++ fluent setters, including their
    validation and the side effect that ``with_population_members``
    CLEARS any initial population while ``with_initial_population``
    overwrites ``population_members``. They mutate and return ``self``,
    matching the C++ ``Configuration&`` returns.
    """

    strategy: Strategy = Strategy.BestMemberWithJitter
    crossover_type: CrossoverType = CrossoverType.Normal
    population_members: int = 100
    stepsize_weight: float = 0.2
    crossover_probability: float = 0.9
    seed: int = 0
    apply_bounds: bool = True
    crossover_is_adaptive: bool = False
    initial_population: list[npt.NDArray[np.float64]] = field(
        default_factory=lambda: cast("list[npt.NDArray[np.float64]]", [])
    )
    upper_bound: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    lower_bound: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )

    def with_bounds(self, b: bool = True) -> Configuration:
        """Enable/disable the post-crossover bounds mirror."""
        self.apply_bounds = b
        return self

    def with_crossover_probability(self, p: float) -> Configuration:
        """Set the crossover probability; must lie in [0, 1]."""
        qassert.require(
            0.0 <= p <= 1.0, f"Crossover probability ({p:g}) must be in [0,1] range"
        )
        self.crossover_probability = p
        return self

    def with_population_members(self, n: int) -> Configuration:
        """Set the population size and DISCARD any initial population."""
        qassert.require(n > 0, "Positive number of population members required")
        self.population_members = n
        self.initial_population.clear()
        return self

    def with_initial_population(
        self, c: list[npt.NDArray[np.float64]]
    ) -> Configuration:
        """Supply an explicit initial population (sets ``population_members``)."""
        self.initial_population = [v.astype(np.float64, copy=True) for v in c]
        self.population_members = len(c)
        return self

    def with_upper_bound(self, u: npt.NDArray[np.float64]) -> Configuration:
        """Override the constraint's upper bound."""
        self.upper_bound = u.astype(np.float64, copy=True)
        return self

    def with_lower_bound(self, low: npt.NDArray[np.float64]) -> Configuration:
        """Override the constraint's lower bound."""
        self.lower_bound = low.astype(np.float64, copy=True)
        return self

    def with_seed(self, s: int) -> Configuration:
        """Seed the Mersenne twister."""
        self.seed = s
        return self

    def with_adaptive_crossover(self, b: bool = True) -> Configuration:
        """Enable Brest-style self-adaptation of the crossover probability."""
        self.crossover_is_adaptive = b
        return self

    def with_stepsize_weight(self, w: float) -> Configuration:
        """Set the differential weight F; must lie in [0, 2]."""
        qassert.require(0.0 <= w <= 2.0, f"Step size weight ({w:g}) must be in [0,2] range")
        self.stepsize_weight = w
        return self

    def with_crossover_type(self, t: CrossoverType) -> Configuration:
        """Select the crossover-probability transform."""
        self.crossover_type = t
        return self

    def with_strategy(self, s: Strategy) -> Configuration:
        """Select the mutation strategy."""
        self.strategy = s
        return self


class DifferentialEvolution(OptimizationMethod):
    """Differential Evolution optimizer.

    # C++ parity: ``class DifferentialEvolution`` in
    # ql/math/optimization/differentialevolution.{hpp,cpp} (v1.43).

    ``Configuration.seed`` defaults to 0, which — in C++ and in pquantlib
    alike — routes ``MersenneTwisterUniformRng`` through the clock-based
    ``SeedGenerator``. A default-configured optimizer is therefore NOT
    reproducible; supply an explicit non-zero seed via
    ``Configuration().with_seed(...)`` when the result has to be.
    """

    Strategy = Strategy
    CrossoverType = CrossoverType
    Candidate = Candidate
    Configuration = Configuration

    __slots__ = (
        "_best_values",
        "_configuration",
        "_curr_gen_crossover",
        "_curr_gen_size_weights",
        "_lower_bound",
        "_rng",
        "_upper_bound",
    )

    def __init__(self, configuration: Configuration | None = None) -> None:
        # C++ parity: differentialevolution.hpp:163-164 — the configuration
        # is stored BY VALUE (so later mutation of the caller's object is
        # invisible) and the RNG is seeded from it.
        conf = copy.deepcopy(Configuration() if configuration is None else configuration)
        self._configuration: Configuration = conf
        self._rng: MersenneTwisterUniformRng = MersenneTwisterUniformRng(conf.seed)
        self._upper_bound: Array = np.zeros(0)
        self._lower_bound: Array = np.zeros(0)
        self._curr_gen_size_weights: Array = np.zeros(0)
        self._curr_gen_crossover: Array = np.zeros(0)
        self._best_values: Array = np.zeros(0)

    @property
    def configuration(self) -> Configuration:
        """The configuration this optimizer was built with.

        # C++ parity: differentialevolution.hpp:168-170.
        """
        return self._configuration

    # A population is a matrix here, with one member per row, and the list of its costs.

    # --- internals -------------------------------------------------------

    def _randomize(self, items: MutableSequence[Any]) -> None:
        """In-place Fisher-Yates shuffle driven by ``next_int32``.

        # C++ parity: differentialevolution.cpp:36-43 — ``randomize``.
        """
        next_int32 = self._rng.next_int32
        for i in range(len(items) - 1, 0, -1):
            j = next_int32() % (i + 1)
            items[i], items[j] = items[j], items[i]

    def _rotate_array(self, a: Array) -> list[float]:
        """The components of ``a``, shuffled.

        # C++ parity: differentialevolution.cpp:351-354 — ``rotateArray``.
        """
        out: list[float] = a.tolist()
        self._randomize(out)
        return out

    def _adapt_size_weights(self) -> None:
        """Brest-style self-adaptation of the differential weights.

        # C++ parity: differentialevolution.cpp:356-368 — note both the
        # gate draw and the value draw come from the same stream, and the
        # new weight is ``0.1 + u * 0.9`` (so its range is [0.1, 1.0),
        # despite the variable being called ``sizeWeightUpperBound``).
        """
        size_weight_lower_bound = 0.1
        size_weight_upper_bound = 0.9
        size_weight_change_prob = 0.1
        next_real = self._rng.next_real
        for i in range(self._curr_gen_size_weights.size):
            if next_real() < size_weight_change_prob:
                self._curr_gen_size_weights[i] = (
                    size_weight_lower_bound + next_real() * size_weight_upper_bound
                )

    def _adapt_crossover(self) -> None:
        """Self-adaptation of the crossover probabilities.

        # C++ parity: differentialevolution.cpp:370-376.
        """
        crossover_change_prob = 0.1
        next_real = self._rng.next_real
        for i in range(self._curr_gen_crossover.size):
            if next_real() < crossover_change_prob:
                self._curr_gen_crossover[i] = next_real()

    def _initial_population(self, problem: Problem) -> Matrix:
        """Member 0 from ``current_value``, the rest uniformly in the box.

        # C++ parity: differentialevolution.cpp:378-395.
        """
        size = int(problem.current_value.size)
        population: Matrix = np.empty((self._configuration.population_members, size))
        population[0] = problem.current_value
        draws = self._rng.next_reals((len(population) - 1) * size).reshape(-1, size)
        with np.errstate(all="ignore"):
            population[1:] = self._lower_bound + (self._upper_bound - self._lower_bound) * draws
        return population

    def _get_mutation_probabilities(self, dim: int) -> Array:
        """Per-member crossover probability after the ``CrossoverType`` transform.

        # C++ parity: differentialevolution.cpp:323-349.
        """
        crossover = self._curr_gen_crossover
        if self._configuration.crossover_type == CrossoverType.Normal:
            return crossover
        if self._configuration.crossover_type == CrossoverType.Binomial:
            return crossover * (1.0 - 1.0 / dim) + 1.0 / dim
        if self._configuration.crossover_type == CrossoverType.Exponential:
            return np.array(
                [divide(1.0 - power(c, dim), dim * (1.0 - c)) for c in crossover.tolist()], dtype=np.float64
            )
        qassert.fail(f"Unknown crossover type ({int(self._configuration.crossover_type)})")

    def _crossover(self, old: Matrix, mutants: Matrix, mirror: Matrix, problem: Problem) -> tuple[Matrix, list[float]]:
        """Recombine, mirror out-of-bounds coordinates, and price.

        # C++ parity: differentialevolution.cpp:259-321.
        """
        if self._configuration.crossover_is_adaptive:
            self._adapt_crossover()

        members, dim = old.shape
        probabilities = self._get_mutation_probabilities(dim)
        # one draw per component, and one probability for all components of a member
        draws = self._rng.next_reals(members * dim).reshape(members, dim)
        mask = np.where(draws < probabilities[:members, np.newaxis], 1.0, 0.0)
        with np.errstate(all="ignore"):
            population = old * (1.0 - mask) + mutants * mask

        if self._configuration.apply_bounds:
            outside = (population > self._upper_bound) | (population < self._lower_bound)
            for i, j in np.argwhere(outside).tolist():
                value, mirrored = float(population[i, j]), float(mirror[i, j])
                upper, lower = float(self._upper_bound[j]), float(self._lower_bound[j])
                if value > upper:
                    value = upper + self._rng.next_real() * (mirrored - upper)
                if value < lower:
                    value = lower + self._rng.next_real() * (mirrored - lower)
                population[i, j] = value

        costs: list[float] = []
        for member in population:
            try:
                cost = problem.value(member)
            except LibraryException:
                cost = QL_MAX_REAL
            costs.append(cost if math.isfinite(cost) else QL_MAX_REAL)
        return population, costs

    @np.errstate(all="ignore")
    def _mutate(self, old: Matrix) -> tuple[Matrix, Matrix]:
        """The mutants of a population and the members towards which they are mirrored at the bounds.

        # C++ parity: differentialevolution.cpp:109-257 — ``calculateNextGeneration``.
        """
        conf = self._configuration
        weight = conf.stepsize_weight
        members, dim = old.shape
        best = self._best_values
        order = list(range(members))

        def shuffled() -> Matrix:
            """The members after one more shuffle."""
            self._randomize(order)
            return old[order]

        mutants: Matrix
        mirror: Matrix
        if conf.strategy == Strategy.BestMemberWithJitter:
            shuffled1, population = shuffled(), shuffled()
            jitter = self._rng.next_reals(members * dim).reshape(members, dim)
            mutants = best + (shuffled1 - population) * (0.0001 * jitter + weight)
            mirror = np.tile(best, (members, 1))

        elif conf.strategy == Strategy.CurrentToBest2Diffs:
            shuffled1, population = shuffled(), shuffled()
            mutants = old + weight * (best - old) + weight * (population - shuffled1)
            mirror = shuffled1

        elif conf.strategy in _THREE_SHUFFLES:
            shuffled1, shuffled2, population = shuffled(), shuffled(), shuffled()
            mirror = shuffled1
            if conf.strategy == Strategy.Rand1Standard:
                mutants = population + weight * (shuffled1 - shuffled2)

            elif conf.strategy == Strategy.Rand1DiffWithPerVectorDither:
                f_weights = (1.0 - weight) * self._rng.next_reals(dim) + weight
                mutants = population + f_weights * (shuffled1 - shuffled2)

            elif conf.strategy == Strategy.Rand1DiffWithDither:
                f_weight = (1.0 - weight) * self._rng.next_real() + weight
                mutants = population + f_weight * (shuffled1 - shuffled2)

            elif conf.strategy == Strategy.EitherOrWithOptimalRecombination:
                if self._rng.next_real() < 0.5:
                    mutants = old + weight * (shuffled1 - shuffled2)
                else:
                    # Invariant with respect to the probF weight used.
                    k = 0.5 * (weight + 1)
                    mutants = old + k * (shuffled1 - shuffled2 - 2.0 * population)

            else:  # Rand1SelfadaptiveWithRotation
                self._adapt_size_weights()
                mutants = best + self._curr_gen_size_weights[:members, np.newaxis] * (shuffled1 - shuffled2)
                for i in range(members):
                    if self._rng.next_real() < 0.1:
                        mutants[i] = self._rotate_array(best)

        else:
            qassert.fail(f"Unknown strategy ({int(conf.strategy)})")

        return mutants, mirror

    # --- OptimizationMethod ---------------------------------------------

    def _bounds(self, configured: Array, of_constraint: Array, size: int, which: str) -> Array:
        if configured.size == 0:
            return of_constraint
        qassert.require(
            configured.size == size, f"wrong {which} bound size in differential evolution configuration"
        )
        return configured

    def minimize(self, problem: Problem, end_criteria: EndCriteria) -> Type:
        # C++ parity: differentialevolution.cpp:47-107.
        problem.reset()

        conf = self._configuration
        start = problem.current_value
        size = int(start.size)
        self._upper_bound = self._bounds(conf.upper_bound, problem.constraint.upper_bound(start), size, "upper")
        self._lower_bound = self._bounds(conf.lower_bound, problem.constraint.lower_bound(start), size, "lower")
        self._curr_gen_size_weights = np.full(conf.population_members, conf.stepsize_weight, dtype=np.float64)
        self._curr_gen_crossover = np.full(conf.population_members, conf.crossover_probability, dtype=np.float64)

        # These costs go through ``cost_function.value`` and so are not counted by the problem.
        cost_of = problem.cost_function.value
        population: Matrix
        if conf.initial_population:
            for values in conf.initial_population:
                qassert.require(values.size == size, "wrong values size in initial population")
            population = np.array(conf.initial_population, dtype=np.float64)
            costs = [cost_of(member) for member in population]
        else:
            population = self._initial_population(problem)
            costs = [cost_of(member) for member in population]
            costs[1:] = [cost if math.isfinite(cost) else QL_MAX_REAL for cost in costs[1:]]

        order = _cheapest_first(costs)
        population = population[order]
        self._best_values = population[0].copy()
        best_cost = fx_old = costs[order[0]]
        iteration = 0
        stationary_point_iteration = 0

        # Main loop — calculate consecutive emerging populations.
        while True:
            hit = end_criteria.check_max_iterations(iteration)
            iteration += 1
            if hit is not None:
                break
            population, costs = self._crossover(population, *self._mutate(population), problem)
            order = _cheapest_first(costs)
            population = population[order]
            fx_new = costs[order[0]]
            if fx_new < best_cost:
                self._best_values, best_cost = population[0].copy(), fx_new
            stationary_point_iteration, hit = end_criteria.check_stationary_function_value(
                fx_old, fx_new, stationary_point_iteration
            )
            if hit is not None:
                break
            fx_old = fx_new

        problem.set_current_value(self._best_values)
        problem.set_function_value(best_cost)
        return hit

    @staticmethod
    def partial_sort_front(population: list[Candidate]) -> None:
        """Bring the cheapest candidate to index 0, in the way of :func:`_cheapest_first`."""
        population[:] = [population[i] for i in _cheapest_first([c.cost for c in population])]


_THREE_SHUFFLES = (
    Strategy.Rand1Standard,
    Strategy.Rand1DiffWithPerVectorDither,
    Strategy.Rand1DiffWithDither,
    Strategy.EitherOrWithOptimalRecombination,
    Strategy.Rand1SelfadaptiveWithRotation,
)


def _cheapest_first(costs: list[float]) -> list[int]:
    """The order of the members after the cheapest was brought to the front, swapping while scanning.

    # C++ parity: ``std::partial_sort(population.begin(),
    # population.begin() + 1, population.end(), sort_by_cost())``
    # (differentialevolution.cpp:85-86 and :94-95).

    The standard only guarantees the FIRST element; the permutation of
    the rest is unspecified — and it is observable here, because the
    next generation runs a seeded Fisher-Yates shuffle over exactly
    this array. Both libc++ and libstdc++ reduce to the same loop when
    the sorted range has length one: make a one-element heap, then for
    every later element that compares smaller, SWAP it with the front
    (the sift-down and the final sort-heap are no-ops on a heap of
    one). So ``[5, 3, 1]`` becomes ``[1, 5, 3]``, not ``[1, 3, 5]``.
    """
    order = list(range(len(costs)))
    cheapest = costs[0]
    for i, cost in enumerate(costs):
        if cost < cheapest:
            order[0], order[i] = order[i], order[0]
            cheapest = cost
    return order
