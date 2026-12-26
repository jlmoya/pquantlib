"""LogNormalFwdRateEvolver — what the evolvers of log-normal forward rates have in common.

C++ has no such class. There each evolver repeats this code and evolves one path after the other. Here the paths to come
are evolved together, which is much faster in Python. The numbers are the same: each is calculated from the same ones in
the same order.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Final

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array, inner_product
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.driftcomputation.lmm_drift_calculator import LMMDriftCalculator
from pquantlib.models.marketmodels.evolution_description import check_compatibility
from pquantlib.models.marketmodels.evolver import MarketModelEvolver

if TYPE_CHECKING:
    from pquantlib.models.marketmodels.brownian_generator import BrownianGeneratorFactory
    from pquantlib.models.marketmodels.curve_state import CurveState
    from pquantlib.models.marketmodels.market_model import MarketModel

# A new initial state makes the evolved paths useless, so it is followed by few of them and then by more and more.
_FIRST_PATHS_AT_ONCE: Final[int] = 16
_PATHS_AT_ONCE: Final[int] = 128


def sum_of_products(coefficients: Array, values: Array) -> Array:
    """The matrix product of ``coefficients`` with ``values``, which has a column for each path.

    The terms are added from the first to the last like those of C++'s ``std::inner_product``.
    """
    return np.add.accumulate(coefficients[:, :, np.newaxis] * values, axis=1)[:, -1]


class LogNormalFwdRateEvolver(MarketModelEvolver):
    """Base of the evolvers of log-normal forward rates."""

    def __init__(
        self,
        market_model: MarketModel,
        factory: BrownianGeneratorFactory,
        numeraires: list[int],
        initial_step: int = 0,
    ) -> None:
        evolution = market_model.evolution()
        self._market_model = market_model
        self._numeraires = list(numeraires)
        self._initial_step = initial_step
        self._number_of_rates = market_model.number_of_rates()
        self._number_of_factors = market_model.number_of_factors()
        self._curve_state = LMMCurveState(evolution.rate_times())
        self._initial_rates = np.array(market_model.initial_rates(), dtype=np.float64)[:, np.newaxis]
        self._displacements = np.array(market_model.displacements(), dtype=np.float64)[:, np.newaxis]
        self._initial_log_forwards = np.zeros((self._number_of_rates, 1))
        self._initial_drifts = np.zeros((self._number_of_rates, 1))
        self._alive = evolution.first_alive_rate()

        check_compatibility(evolution, numeraires)

        self._steps = evolution.number_of_steps()
        self._generator = factory.create(self._number_of_factors, self._steps - initial_step)
        self._current_step = initial_step

        self._pseudo_roots: list[Array] = []
        self._calculators: list[LMMDriftCalculator] = []
        self._fixed_drifts: list[Array] = []
        for j in range(self._steps):
            a = np.array(market_model.pseudo_root(j), dtype=np.float64)
            self._pseudo_roots.append(a)
            self._calculators.append(
                LMMDriftCalculator(
                    a, market_model.displacements(), evolution.rate_taus(), numeraires[j], self._alive[j]
                )
            )
            variances = [inner_product(row, row) for row in a.tolist()]
            self._fixed_drifts.append(np.array([-0.5 * v for v in variances])[:, np.newaxis])

        # The paths drawn from the generator: their weights, and by step the brownians by factor and path.
        self._path_weights: list[float] = []
        self._step_weights: list[list[float]] = []
        self._brownians: list[Array] = []
        # The paths that are evolved: by step and path the forward rates.
        self._evolved_forwards: list[list[list[float]]] = []
        self._first_evolved = 0
        self._end_of_evolved = 0
        self._current_path = -1
        self._paths_at_once = _FIRST_PATHS_AT_ONCE

        self._set_forwards(market_model.initial_rates())

    @abstractmethod
    def _evolve(self, step: int, brownians: Array, forwards: Array, log_forwards: Array) -> None:
        """Takes all paths over a step: ``forwards`` and ``log_forwards`` have a row for each rate."""

    def _drifts(self, step: int, forwards: Array) -> Array:
        """The drifts at the start of a step."""
        if step > self._initial_step:
            return self._calculators[step].compute_paths(forwards)
        return self._initial_drifts

    def _set_forwards(self, forwards: list[float]) -> None:
        # C++ parity: setForwards.
        qassert.require(len(forwards) == self._number_of_rates, "mismatch between forwards and rateTimes")
        displacements = self._market_model.displacements()
        logs = [ieee.log(f + d) for f, d in zip(forwards, displacements, strict=True)]
        self._initial_log_forwards = np.array(logs, dtype=np.float64)[:, np.newaxis]
        drifts = [0.0] * self._number_of_rates
        self._calculators[self._initial_step].compute(forwards, drifts)
        self._initial_drifts = np.array(drifts, dtype=np.float64)[:, np.newaxis]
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

        forwards = np.repeat(self._initial_rates, end - first, axis=1)
        log_forwards = np.repeat(self._initial_log_forwards, end - first, axis=1)
        self._evolved_forwards = []
        with np.errstate(all="ignore"):
            for step in range(self._initial_step, self._steps):
                brownians = self._brownians[step - self._initial_step][:, first:end]
                self._evolve(step, brownians, forwards, log_forwards)
                self._evolved_forwards.append(forwards.T.tolist())
        self._first_evolved = first
        self._end_of_evolved = end

    def numeraires(self) -> list[int]:
        return self._numeraires

    def set_initial_state(self, curve_state: CurveState) -> None:
        self._set_forwards(curve_state.forward_rates())

    def start_new_path(self) -> float:
        self._current_step = self._initial_step
        self._current_path += 1
        if self._current_path >= self._end_of_evolved:
            self._evolve_paths()
        return self._path_weights[self._current_path]

    def advance_step(self) -> float:
        step = self._current_step - self._initial_step
        self._curve_state.set_on_forward_rates(
            self._evolved_forwards[step][self._current_path - self._first_evolved]
        )
        self._current_step += 1
        return self._step_weights[self._current_path][step]

    def current_step(self) -> int:
        return self._current_step

    def current_state(self) -> CurveState:
        return self._curve_state


__all__ = ["LogNormalFwdRateEvolver", "sum_of_products"]
