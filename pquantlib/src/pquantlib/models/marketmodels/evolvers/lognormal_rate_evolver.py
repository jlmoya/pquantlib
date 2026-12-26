"""LogNormalRateEvolver — what the evolvers of log-normal rates have in common.

C++ has no such class. There each evolver repeats this code and evolves one path after the other. Here the paths to come
are evolved together, which is much faster in Python. The numbers are the same: each is calculated from the same ones in
the same order.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, Protocol

import numpy as np

from pquantlib.math import elementwise, ieee
from pquantlib.math.array import Array, inner_product
from pquantlib.models.marketmodels.evolution_description import check_compatibility
from pquantlib.models.marketmodels.evolver import MarketModelEvolver

if TYPE_CHECKING:
    from pquantlib.math.matrix import Matrix
    from pquantlib.models.marketmodels.brownian_generator import BrownianGeneratorFactory
    from pquantlib.models.marketmodels.market_model import MarketModel

# A new initial state makes the evolved paths useless, so it is followed by few of them and then by more and more.
_FIRST_PATHS_AT_ONCE: Final[int] = 16
_PATHS_AT_ONCE: Final[int] = 128


def sum_of_products(coefficients: Array, values: Array) -> Array:
    """The matrix product of ``coefficients`` with ``values``, which has a column for each path.

    The terms are added from the first to the last like those of C++'s ``std::inner_product``.
    """
    return np.add.accumulate(coefficients[:, :, np.newaxis] * values, axis=1)[:, -1]


class PathsDriftCalculator(Protocol):
    """A drift calculator that takes many paths at once."""

    def compute_paths(self, rates: Array, /) -> Array:
        """The drifts; they and the rates have a row for each rate and a column for each path."""
        ...


class LogNormalRateEvolver[Calculator: PathsDriftCalculator](MarketModelEvolver):
    """Base of the evolvers of log-normal rates.

    ``drift_calculator`` makes the calculator of a step from its pseudo-root, the displacements, the accrual times, the
    numeraire and the first alive rate.
    """

    def __init__(
        self,
        market_model: MarketModel,
        factory: BrownianGeneratorFactory,
        numeraires: list[int],
        initial_step: int,
        drift_calculator: Callable[[Matrix, list[float], list[float], int, int], Calculator],
    ) -> None:
        evolution = market_model.evolution()
        self._market_model = market_model
        self._numeraires = list(numeraires)
        self._initial_step = initial_step
        self._number_of_rates = market_model.number_of_rates()
        self._number_of_factors = market_model.number_of_factors()
        self._initial_rates = np.array(market_model.initial_rates(), dtype=np.float64)[:, np.newaxis]
        self._displacements = np.array(market_model.displacements(), dtype=np.float64)[:, np.newaxis]
        self._initial_log_rates = np.zeros((self._number_of_rates, 1))
        self._initial_drifts = np.zeros((self._number_of_rates, 1))
        self._alive = evolution.first_alive_rate()

        check_compatibility(evolution, numeraires)

        self._steps = evolution.number_of_steps()
        self._generator = factory.create(self._number_of_factors, self._steps - initial_step)
        self._current_step = initial_step

        self._pseudo_roots: list[Array] = []
        self._calculators: list[Calculator] = []
        self._fixed_drifts: list[Array] = []
        for j in range(self._steps):
            a = np.array(market_model.pseudo_root(j), dtype=np.float64)
            self._pseudo_roots.append(a)
            self._calculators.append(
                drift_calculator(
                    a, market_model.displacements(), evolution.rate_taus(), numeraires[j], self._alive[j]
                )
            )
            variances = [inner_product(row, row) for row in a.tolist()]
            self._fixed_drifts.append(np.array([-0.5 * v for v in variances])[:, np.newaxis])

        # The paths drawn from the generator: their weights, and by step the brownians by factor and path.
        self._path_weights: list[float] = []
        self._step_weights: list[list[float]] = []
        self._brownians: list[Array] = []
        # The paths that are evolved: by step and path the rates.
        self._evolved_rates: list[list[list[float]]] = []
        self._first_evolved = 0
        self._end_of_evolved = 0
        self._current_path = -1
        self._paths_at_once = _FIRST_PATHS_AT_ONCE

        self._set_initial_rates(market_model.initial_rates())

    @abstractmethod
    def _evolve(self, step: int, brownians: Array, rates: Array, log_rates: Array, /) -> None:
        """Takes all paths over a step: ``rates`` and ``log_rates`` have a row for each rate."""

    @abstractmethod
    def _set_curve_state(self, rates: list[float]) -> None:
        """Sets the curve state on the rates that are evolved."""

    def _predict_and_correct(self, step: int, brownians: Array, rates: Array, log_rates: Array) -> None:
        """``_evolve`` of the predictor-corrector evolvers."""
        # we're going from T1 to T2.
        alive = self._alive[step]
        displacements = self._displacements[alive:]

        # a) compute drifts D1 at T1.
        drifts1 = self._drifts(step, rates)[alive:]

        # b) evolve rates up to T2 using D1.
        logs = log_rates[alive:]
        logs += drifts1 + self._fixed_drifts[step][alive:]
        logs += sum_of_products(self._pseudo_roots[step][alive:], brownians)
        rates[alive:] = elementwise.exp(logs) - displacements

        # c) recompute drifts D2 using the predicted rates.
        drifts2 = self._calculators[step].compute_paths(rates)[alive:]

        # d) correct rates using both drifts.
        logs += (drifts2 - drifts1) / 2.0
        rates[alive:] = elementwise.exp(logs) - displacements

    def _drifts(self, step: int, rates: Array) -> Array:
        """The drifts at the start of a step."""
        if step > self._initial_step:
            return self._calculators[step].compute_paths(rates)
        return self._initial_drifts

    def _set_initial_rates(self, rates: list[float]) -> None:
        displacements = self._market_model.displacements()
        logs = [ieee.log(r + d) for r, d in zip(rates, displacements, strict=True)]
        self._initial_log_rates = np.array(logs, dtype=np.float64)[:, np.newaxis]
        column = np.array(rates, dtype=np.float64)[:, np.newaxis]
        with np.errstate(all="ignore"):
            self._initial_drifts = self._calculators[self._initial_step].compute_paths(column)
        # The paths evolved from the state before are not used.
        self._end_of_evolved = self._current_path + 1
        self._paths_at_once = _FIRST_PATHS_AT_ONCE

    def _draw_paths(self, count: int) -> None:
        self._path_weights = []
        self._step_weights = []
        brownians: list[list[list[float]]] = []
        for _ in range(count):
            self._path_weights.append(self._generator.next_path())
            weights: list[float] = []
            steps: list[list[float]] = []
            for _ in range(self._initial_step, self._steps):
                output = [0.0] * self._number_of_factors
                weights.append(self._generator.next_step(output))
                steps.append(output)
            self._step_weights.append(weights)
            brownians.append(steps)
        self._brownians = list(np.array(brownians, dtype=np.float64).transpose(1, 2, 0))

    def _evolve_paths(self) -> None:
        """Evolves the current path and some of the next ones."""
        if self._current_path == len(self._path_weights):
            self._draw_paths(min(self._paths_at_once, self._generator.paths_in_advance()))
            self._current_path = 0
        first = self._current_path
        end = min(first + self._paths_at_once, len(self._path_weights))
        self._paths_at_once = min(2 * self._paths_at_once, _PATHS_AT_ONCE)

        rates = np.repeat(self._initial_rates, end - first, axis=1)
        log_rates = np.repeat(self._initial_log_rates, end - first, axis=1)
        self._evolved_rates = []
        with np.errstate(all="ignore"):
            for step in range(self._initial_step, self._steps):
                brownians = self._brownians[step - self._initial_step][:, first:end]
                self._evolve(step, brownians, rates, log_rates)
                self._evolved_rates.append(rates.T.tolist())
        self._first_evolved = first
        self._end_of_evolved = end

    def numeraires(self) -> list[int]:
        return self._numeraires

    def start_new_path(self) -> float:
        self._current_step = self._initial_step
        self._current_path += 1
        if self._current_path >= self._end_of_evolved:
            self._evolve_paths()
        return self._path_weights[self._current_path]

    def advance_step(self) -> float:
        step = self._current_step - self._initial_step
        self._set_curve_state(self._evolved_rates[step][self._current_path - self._first_evolved])
        self._current_step += 1
        return self._step_weights[self._current_path][step]

    def current_step(self) -> int:
        return self._current_step


__all__ = ["LogNormalRateEvolver", "PathsDriftCalculator", "sum_of_products"]
