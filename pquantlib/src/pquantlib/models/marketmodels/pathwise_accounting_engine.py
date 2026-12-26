"""Pathwise (Giles-Glasserman smoking-adjoints) accounting engines.

# C++ parity: ql/models/marketmodels/pathwiseaccountingengine.{hpp,cpp}
# (v1.43) — ``PathwiseAccountingEngine`` (Deltas),
# ``PathwiseVegasAccountingEngine`` and
# ``PathwiseVegasOuterAccountingEngine`` (Deltas + Vegas).

Collects cash flows along a market-model simulation for the pathwise
(Giles-Glasserman smoking-adjoints) computation of Deltas — and, for the two
Vegas engines, of Vegas as well. All three work with a displaced LMM and need
the model's pseudo-roots + displacements; the backwards sweep accumulates the
per-rate sensitivity matrix ``V`` from the generated cash flows.

The two Vegas engines differ only in *when* the vega bumps are contracted
against the rate/pseudo-root Jacobian:

- ``PathwiseVegasAccountingEngine`` contracts as EARLY as possible — its
  ``RatePseudoRootJacobian`` already carries the bumps, so each path
  accumulates one number per (product, bump).
- ``PathwiseVegasOuterAccountingEngine`` contracts as LATE as possible — it
  uses ``RatePseudoRootJacobianAllElements`` to accumulate one number per
  (product, step, rate, factor) "elementary vega", and only the final
  ``multiple_path_values`` combines those means with the bumps.
  ``multiple_path_values_elementary`` exposes the un-contracted means.

Divergences from C++:

- C++ takes ``ext::shared_ptr<LogNormalFwdRateEuler>`` because the recursion
  is intimately tied to log-normal Euler evolution. The Delta-only engine
  ported here calls just the generic ``MarketModelEvolver`` interface
  (``start_new_path`` / ``current_step`` / ``advance_step`` /
  ``current_state``), so it is typed against that abstract base; the two
  Vegas engines additionally need ``browniansThisStep`` and so are typed
  against ``LogNormalFwdRateEuler`` exactly as in C++.
- ``SequenceStatisticsInc&`` -> any ``add(values, weight)`` accumulator.
- The Vegas engines' ``multiplePathValues(std::vector<Real>& means,
  std::vector<Real>& errors, Size)`` out-parameters -> the same two lists,
  resized and filled in place (mirroring the C++ out-parameter contract).
- What the three engines have in common is in a base class; in C++ each repeats it. The backwards computation treats
  all products, rates and factors of a step together, with the additions in the order of C++.
- ``Clone<MarketModelPathwiseMultiProduct>`` -> ``product.clone()``.
- ``std::sqrt`` of a negative variance yields NaN in C++; ``math.sqrt``
  raises, so the standard-error loop maps a negative argument to ``nan``
  explicitly.
"""

from __future__ import annotations

import bisect
import math
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.models.marketmodels.evolution_description import money_market_measure
from pquantlib.models.marketmodels.pathwise_discounter import (
    MarketModelPathwiseDiscounter,
)
from pquantlib.models.marketmodels.pathwisegreeks.rate_pseudo_root_jacobian import (
    RatePseudoRootJacobian,
    RatePseudoRootJacobianAllElements,
)

if TYPE_CHECKING:
    from pquantlib.math.array import Array
    from pquantlib.math.matrix import Matrix
    from pquantlib.models.marketmodels.evolver import MarketModelEvolver
    from pquantlib.models.marketmodels.evolvers.lognormal_fwd_rate_euler import (
        LogNormalFwdRateEuler,
    )
    from pquantlib.models.marketmodels.market_model import MarketModel
    from pquantlib.models.marketmodels.pathwise_multi_product import (
        MarketModelPathwiseMultiProduct,
        PathwiseCashFlow,
    )


type Indices = npt.NDArray[np.intp]


class SequenceStatsLike(Protocol):
    """Minimal sequence-statistics protocol (C++ ``SequenceStatisticsInc``)."""

    def add(self, values: list[float], weight: float, /) -> None: ...


class _PathwiseEngine:
    """The simulation of a path and the backwards computation of the derivatives of the deflated cash flows."""

    def __init__(
        self,
        evolver: MarketModelEvolver,
        product: MarketModelPathwiseMultiProduct,
        pseudo_root_structure: MarketModel,
        initial_numeraire_value: float,
    ) -> None:
        self._evolver = evolver
        self._product = product.clone()
        self._pseudo_root_structure = pseudo_root_structure
        self._initial_numeraire_value = initial_numeraire_value
        self._number_products = self._product.number_of_products()
        self._do_deflation = not self._product.already_deflated()

        self._number_rates = pseudo_root_structure.number_of_rates()
        self._number_steps = pseudo_root_structure.number_of_steps()
        n_rates = self._number_rates
        n_steps = self._number_steps
        evolution = pseudo_root_structure.evolution()
        self._pseudo_roots = [
            np.array(pseudo_root_structure.pseudo_root(i), dtype=np.float64) for i in range(n_steps)
        ]
        self._taus = np.array(evolution.rate_taus(), dtype=np.float64)
        self._initial_rates = list(pseudo_root_structure.initial_rates())

        cash_flow_times = self._product.possible_cash_flow_times()
        self._number_cash_flows_this_step = [0] * self._number_products
        self._deflator_and_derivatives = [0.0] * (n_rates + 1)

        # The state after each step, from the second row on. The first discount is that of the first rate time, 1.
        self._discounts = np.zeros((n_steps + 1, n_rates + 1), dtype=np.float64)
        self._discounts[:, 0] = 1.0
        self._libor_ratios = np.zeros((n_steps + 1, n_rates), dtype=np.float64)
        self._steps_discounts_squared = np.zeros((n_steps + 1, n_rates), dtype=np.float64)
        self._libor_rates = np.zeros((n_steps + 1, n_rates), dtype=np.float64)

        # By product: the value, and by step (from the second row on) the derivatives with respect to the rates.
        self._numeraires_held = np.zeros(self._number_products, dtype=np.float64)
        self._v = np.zeros((n_steps + 1, self._number_products, n_rates), dtype=np.float64)
        # By cash flow time and product.
        self._number_cash_flows_this_index = np.zeros((len(cash_flow_times), self._number_products), dtype=np.int64)
        self._total_cash_flows_this_index = np.zeros(
            (len(cash_flow_times), self._number_products, n_rates + 1), dtype=np.float64
        )

        self._cash_flows_generated: list[list[PathwiseCashFlow]] = []
        for _ in range(self._number_products):
            row: list[PathwiseCashFlow] = []
            for _ in range(self._product.max_number_of_cash_flows_per_product_per_step()):
                cash_flow = self._product.CashFlow()
                cash_flow.amount = [0.0] * (n_rates + 1)
                row.append(cash_flow)
            self._cash_flows_generated.append(row)

        rate_times = self._product.evolution().rate_times()
        evolution_times = self._product.evolution().evolution_times()
        self._discounters = [MarketModelPathwiseDiscounter(t, rate_times) for t in cash_flow_times]

        # By step the indices of the cash flow times after it and not after the next one.
        self._cash_flow_indices_this_step: list[list[int]] = [[] for _ in range(n_steps)]
        for i, time in enumerate(cash_flow_times):
            index = max(bisect.bisect_right(evolution_times, time) - 1, 0)
            self._cash_flow_indices_this_step[index].append(i)

    def _after_step(
        self, step: int, last_forwards: list[float], discount_ratios: list[float], forwards: list[float]
    ) -> None:
        """What an engine does in the simulation after a step; the first of ``discount_ratios`` is 1."""

    def _after_cash_flow(self, step_index: int, products: Indices, derivatives: Array) -> None:
        """What an engine does with the derivatives of a cash flow of some products."""

    def _after_backward_step(self, step_index: int) -> None:
        """What an engine does when the derivatives at the start of a step are known."""

    def _simulate_path(self) -> int:
        """Evolves a path, collects its cash flows, and returns its last step."""
        n_rates = self._number_rates
        self._number_cash_flows_this_index.fill(0)
        self._total_cash_flows_this_index.fill(0.0)

        weight = self._evolver.start_new_path()
        self._product.reset()

        forwards = self._initial_rates
        first_step = self._evolver.current_step()
        this_step = first_step
        rates = [forwards]
        discounts: list[list[float]] = []
        one_step_discounts: list[list[float]] = []
        done = False
        while not done:
            this_step = self._evolver.current_step()
            weight *= self._evolver.advance_step()
            state = self._evolver.current_state()
            done = self._product.next_time_step(state, self._number_cash_flows_this_step, self._cash_flows_generated)

            last_forwards = forwards
            forwards = list(state.forward_rates())
            ratios = [state.discount_ratio(i + 1, i) for i in range(n_rates)]
            rates.append(forwards)
            one_step_discounts.append(ratios)
            discounts.append([state.discount_ratio(i + 1, 0) for i in range(n_rates)])
            self._after_step(this_step, last_forwards, [1.0, *ratios], forwards)

            for i, number in enumerate(self._number_cash_flows_this_step):
                for cash_flow in self._cash_flows_generated[i][:number]:
                    k = cash_flow.time_index
                    self._number_cash_flows_this_index[k, i] += 1
                    self._total_cash_flows_this_index[k, i] += np.array(cash_flow.amount) * weight

        steps = slice(first_step + 1, this_step + 2)
        all_rates = np.array(rates, dtype=np.float64)
        all_ratios = np.array(one_step_discounts, dtype=np.float64)
        self._libor_rates[steps] = all_rates[1:]
        self._libor_ratios[steps] = all_rates[1:] / all_rates[:-1]
        self._steps_discounts_squared[steps] = all_ratios * all_ratios
        self._discounts[steps, 1:] = discounts
        return this_step

    def _compute_path(self) -> None:
        """The values of a path and their derivatives.

        # C++ parity: pathwiseaccountingengine.cpp, ``singlePathValues`` of the
        # three engines.

        The weight of the path is in the cash flows, which has a lower variance.
        """
        final_step_done = self._simulate_path()
        self._numeraires_held.fill(0.0)
        self._v.fill(0.0)
        flows_found = False

        for current_step in range(self._number_steps - 1, -1, -1):
            step_to_use = min(current_step, final_step_done) + 1
            for index in self._cash_flow_indices_this_step[current_step]:
                products = np.flatnonzero(self._number_cash_flows_this_index[index])
                if products.size > 0:
                    flows_found = True
                    self._add_cash_flow(index, step_to_use, products)

            next_step_index = min(current_step - 1, final_step_done) + 1
            if flows_found and next_step_index != step_to_use:
                self._step_back(self._pseudo_roots[current_step], step_to_use, next_step_index)
                self._after_backward_step(next_step_index)

    def _add_cash_flow(self, index: int, step_index: int, products: Indices) -> None:
        amounts = self._total_cash_flows_this_index[index, products]
        values, derivatives = amounts[:, 0], amounts[:, 1:]
        if self._do_deflation:
            self._discounters[index].get_factors(
                self._libor_rates, self._discounts, step_index, self._deflator_and_derivatives
            )
            deflator = self._deflator_and_derivatives[0]
            derivatives = derivatives * deflator + np.multiply.outer(values, self._deflator_and_derivatives[1:])
            values = values * deflator
        self._numeraires_held[products] += values
        self._v[step_index, products] += derivatives
        self._after_cash_flow(step_index, products, derivatives)

    def _step_back(self, pseudo_root: Matrix, step_index: int, next_step_index: int) -> None:
        v = self._v[step_index]
        terms = (self._libor_rates[step_index] * v)[:, :, np.newaxis] * pseudo_root
        # For each rate the sum over it and the later ones, starting with the last.
        partials = np.add.accumulate(terms[:, ::-1], axis=1)[:, ::-1]
        summands = _sum_in_order(pseudo_root * partials)
        summands *= self._taus * self._steps_discounts_squared[step_index]
        self._v[next_step_index] = v * self._libor_ratios[step_index] + summands


def _sum_in_order(terms: Array) -> Array:
    """The sums over the last axis from the first term to the last; ``numpy.sum`` adds in pairs."""
    return np.add.accumulate(terms, axis=-1)[..., -1]


class PathwiseAccountingEngine(_PathwiseEngine):
    """Engine collecting cash flows for pathwise Delta computation.

    # C++ parity: pathwiseaccountingengine.hpp PathwiseAccountingEngine.
    """

    def multiple_path_values(
        self, stats: SequenceStatsLike, number_of_paths: int
    ) -> None:
        """Run ``number_of_paths`` paths, feeding each value vector to ``stats``.

        # C++ parity: pathwiseaccountingengine.cpp
        # PathwiseAccountingEngine::multiplePathValues.
        """
        n = self._number_products
        for _ in range(number_of_paths):
            self._compute_path()
            values = [0.0] * (n * (self._number_rates + 1))
            values[:n] = (self._numeraires_held * self._initial_numeraire_value).tolist()
            # C++ parity: the derivatives of the product i start at (i + 1) * numberProducts.
            for i, deltas in enumerate((self._v[0] * self._initial_numeraire_value).tolist()):
                start = (i + 1) * n
                values[start : start + self._number_rates] = deltas
            stats.add(values, 1.0)


def _std_error(variance: float, number_of_paths: int) -> float:
    """``sqrt(variance / n)``, returning NaN for a negative argument.

    # C++ parity: ``errors[j] = std::sqrt(variance/numberOfPaths);`` in both
    Vegas engines' ``multiplePathValues``. ``std::sqrt`` of a negative double
    yields NaN; ``math.sqrt`` raises, so the negative branch is mapped
    explicitly rather than allowed to change the control flow.
    """
    arg = variance / number_of_paths
    return ieee.sqrt(arg) if arg >= 0.0 else math.nan


class _PathwiseVegasEngine(_PathwiseEngine):
    """What the two engines with vegas have in common.

    Only works with a displaced LMM evolved by log-normal Euler, and requires
    a discretely-compounding money-market account (the engine derives the
    numeraires itself via ``money_market_measure``). ``vega_bumps`` is indexed
    ``[step][bump]``, each entry a ``(rates, factors)`` pseudo-root bump.
    """

    def __init__(
        self,
        evolver: LogNormalFwdRateEuler,
        product: MarketModelPathwiseMultiProduct,
        pseudo_root_structure: MarketModel,
        vega_bumps: list[list[Matrix]],
        initial_numeraire_value: float,
    ) -> None:
        super().__init__(evolver, product, pseudo_root_structure, initial_numeraire_value)
        self._euler_evolver = evolver
        self._numeraires = money_market_measure(pseudo_root_structure.evolution())
        qassert.require(
            len(vega_bumps) == self._number_steps,
            "we need precisely one vector of vega bumps for each step.",
        )
        self._number_bumps = len(vega_bumps[0])

    def _vegas(self) -> Array:
        """By product the vegas of the path that was computed."""
        raise NotImplementedError

    def _means_and_errors(self, means: list[float], errors: list[float], number_of_paths: int) -> None:
        """By product the value, the deltas and the vegas."""
        sums: Array | None = None
        sums_of_squares: Array | None = None
        for _ in range(number_of_paths):
            self._compute_path()
            values = np.concatenate((self._numeraires_held[:, np.newaxis], self._v[0], self._vegas()), axis=1)
            values *= self._initial_numeraire_value
            if sums is None or sums_of_squares is None:
                sums = np.zeros_like(values)
                sums_of_squares = np.zeros_like(values)
            sums += values
            sums_of_squares += values * values
        if sums is None or sums_of_squares is None:
            qassert.fail("no paths")

        means[:] = (sums / number_of_paths).ravel().tolist()
        mean_squares = (sums_of_squares / number_of_paths).ravel().tolist()
        errors[:] = [
            _std_error(square - mean * mean, number_of_paths) for mean, square in zip(means, mean_squares, strict=True)
        ]


class PathwiseVegasAccountingEngine(_PathwiseVegasEngine):
    """Pathwise Deltas + Vegas, contracting the vega bumps as early as possible.

    # C++ parity: pathwiseaccountingengine.hpp/.cpp
    # PathwiseVegasAccountingEngine.
    """

    def __init__(
        self,
        evolver: LogNormalFwdRateEuler,
        product: MarketModelPathwiseMultiProduct,
        pseudo_root_structure: MarketModel,
        vega_bumps: list[list[Matrix]],
        initial_numeraire_value: float,
    ) -> None:
        super().__init__(evolver, product, pseudo_root_structure, vega_bumps, initial_numeraire_value)
        evolution = pseudo_root_structure.evolution()
        self._jacobian_computers: list[RatePseudoRootJacobian] = []
        for i, bumps in enumerate(vega_bumps):
            qassert.require(
                len(bumps) == self._number_bumps,
                "We must have precisely the same number of bumps for each step.",
            )
            self._jacobian_computers.append(
                RatePseudoRootJacobian(
                    self._pseudo_roots[i],
                    evolution.first_alive_rate()[i],
                    self._numeraires[i],
                    evolution.rate_taus(),
                    bumps,
                    pseudo_root_structure.displacements(),
                )
            )
        # By step a row for each bump.
        self._jacobians_this_path = np.zeros(
            (self._number_steps, self._number_bumps, self._number_rates), dtype=np.float64
        )
        self._vegas_this_path = np.zeros((self._number_products, self._number_bumps), dtype=np.float64)

    def _after_step(
        self, step: int, last_forwards: list[float], discount_ratios: list[float], forwards: list[float]
    ) -> None:
        # As in C++, the discount ratios are those of the new rates (the test suite of C++ takes those of the old ones).
        self._jacobian_computers[step].get_bumps(
            last_forwards,
            discount_ratios,
            forwards,
            self._euler_evolver.browniansThisStep(),
            self._jacobians_this_path[step],
        )

    def _compute_path(self) -> None:
        self._vegas_this_path.fill(0.0)
        super()._compute_path()

    def _contracted(self, derivatives: Array, step: int) -> Array:
        return _sum_in_order(derivatives[:, np.newaxis, :] * self._jacobians_this_path[step])

    def _after_cash_flow(self, step_index: int, products: Indices, derivatives: Array) -> None:
        # The direct dependence of the cash flow on the pseudo-root; the backward steps add the indirect one.
        self._vegas_this_path[products] += self._contracted(derivatives, step_index - 1)

    def _after_backward_step(self, step_index: int) -> None:
        if step_index > 0:
            self._vegas_this_path += self._contracted(self._v[step_index], step_index - 1)

    def _vegas(self) -> Array:
        return self._vegas_this_path

    def multiple_path_values(
        self, means: list[float], errors: list[float], number_of_paths: int
    ) -> None:
        """Run ``number_of_paths`` paths; fill ``means`` / ``errors`` in place.

        # C++ parity: pathwiseaccountingengine.cpp
        # PathwiseVegasAccountingEngine::multiplePathValues.

        Layout per product: ``[price, delta_0..delta_{n-1}, vega_0..vega_{b-1}]``.
        """
        self._means_and_errors(means, errors, number_of_paths)


class PathwiseVegasOuterAccountingEngine(_PathwiseVegasEngine):
    """Pathwise Deltas + Vegas, contracting the vega bumps as late as possible.

    # C++ parity: pathwiseaccountingengine.hpp/.cpp
    # PathwiseVegasOuterAccountingEngine.

    Same Giles-Glasserman recursion as ``PathwiseVegasAccountingEngine``, but
    each path accumulates the ``numberSteps * numberRates * factors``
    *elementary* vegas (derivatives w.r.t. individual pseudo-root elements);
    the linear combinations against ``vega_bumps`` are applied once, to the
    means, in :meth:`multiple_path_values`.
    """

    def __init__(
        self,
        evolver: LogNormalFwdRateEuler,
        product: MarketModelPathwiseMultiProduct,
        pseudo_root_structure: MarketModel,
        vega_bumps: list[list[Matrix]],
        initial_numeraire_value: float,
    ) -> None:
        super().__init__(evolver, product, pseudo_root_structure, vega_bumps, initial_numeraire_value)
        self._vega_bumps = [[np.array(b, dtype=np.float64) for b in step_bumps] for step_bumps in vega_bumps]
        self._factors = pseudo_root_structure.number_of_factors()
        self._number_elementary_vegas = self._number_steps * self._number_rates * self._factors
        evolution = pseudo_root_structure.evolution()
        self._jacobian_computers = [
            RatePseudoRootJacobianAllElements(
                self._pseudo_roots[i],
                evolution.first_alive_rate()[i],
                self._numeraires[i],
                evolution.rate_taus(),
                pseudo_root_structure.displacements(),
            )
            for i in range(self._number_steps)
        ]
        # By step and rate the derivatives with respect to the elements of the pseudo-root.
        self._jacobians_this_path = np.zeros(
            (self._number_steps, self._number_rates, self._number_rates, self._factors), dtype=np.float64
        )

    def _after_step(
        self, step: int, last_forwards: list[float], discount_ratios: list[float], forwards: list[float]
    ) -> None:
        self._jacobian_computers[step].get_bumps(
            last_forwards,
            discount_ratios,
            forwards,
            self._euler_evolver.browniansThisStep(),
            self._jacobians_this_path[step],
        )

    def _vegas(self) -> Array:
        # An element of a pseudo-root affects the evolution of precisely one step.
        derivatives = self._v[1:].transpose(1, 0, 2)
        result = np.zeros((self._number_products, self._number_steps, self._number_rates, self._factors))
        for r in range(self._number_rates):
            result += derivatives[:, :, r, np.newaxis, np.newaxis] * self._jacobians_this_path[:, r]
        return result.reshape(self._number_products, self._number_elementary_vegas)

    def multiple_path_values_elementary(
        self, means: list[float], errors: list[float], number_of_paths: int
    ) -> None:
        """Vegas with respect to the individual pseudo-root elements.

        # C++ parity: pathwiseaccountingengine.cpp
        # PathwiseVegasOuterAccountingEngine::multiplePathValuesElementary.

        Layout per product: ``[price, delta_0.., elementary_vega_0..]`` where
        the elementary vega index is ``m + l*factors + k*rates*factors`` for
        step ``k``, rate ``l``, factor ``m``.
        """
        self._means_and_errors(means, errors, number_of_paths)

    def multiple_path_values(
        self, means: list[float], errors: list[float], number_of_paths: int
    ) -> None:
        """Vegas with respect to ``vega_bumps``.

        # C++ parity: pathwiseaccountingengine.cpp
        # PathwiseVegasOuterAccountingEngine::multiplePathValues.

        Runs the elementary pass and then applies the bump linear combinations
        to the *means*. As in C++, the standard errors of the combined vegas
        are not meaningful and are left at zero — only the price and delta
        errors are carried over.
        """
        all_means: list[float] = []
        all_errors: list[float] = []
        self.multiple_path_values_elementary(all_means, all_errors, number_of_paths)

        n_rates = self._number_rates
        n_steps = self._number_steps
        n_factors = self._factors
        out_data_per_product = 1 + n_rates + self._number_bumps
        in_data_per_product = 1 + n_rates + self._number_elementary_vegas

        size = out_data_per_product * self._number_products
        means[:] = [0.0] * size
        errors[:] = [0.0] * size

        for p in range(self._number_products):
            for i in range(1 + n_rates):
                means[i + p * out_data_per_product] = all_means[i + p * in_data_per_product]
                errors[i + p * out_data_per_product] = all_errors[
                    i + p * in_data_per_product
                ]

            for bump in range(self._number_bumps):
                this_vega = 0.0
                for t in range(n_steps):
                    bump_matrix = self._vega_bumps[t][bump]
                    for r in range(n_rates):
                        for f in range(n_factors):
                            this_vega += float(bump_matrix[r, f]) * all_means[
                                p * in_data_per_product
                                + 1
                                + n_rates
                                + t * n_rates * n_factors
                                + r * n_factors
                                + f
                            ]
                means[p * out_data_per_product + 1 + n_rates + bump] = this_vega
