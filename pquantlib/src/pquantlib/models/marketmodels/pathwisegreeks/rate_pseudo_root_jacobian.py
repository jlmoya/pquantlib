"""RatePseudoRootJacobian — d(evolved rates) / d(pseudo-root element).

# C++ parity: ql/models/marketmodels/pathwisegreeks/ratepseudorootjacobian.
# {hpp,cpp} (v1.42.1).

Computes the derivative of the map taking forward rates one step to the next
with respect to a change in the pseudo-root. Evolution is log-Euler. Three
classes are provided:

- ``RatePseudoRootJacobian`` — the analytic Jacobian contracted against a set
  of pseudo-root bumps (the GG-paper page-95 "B" matrix: one row per bump,
  one column per rate).
- ``RatePseudoRootJacobianAllElements`` — the full element-wise Jacobian (one
  ``Matrix`` per rate; entry ``[k][f]`` is the derivative of that rate with
  respect to pseudo-root element ``[k][f]``).
- ``RatePseudoRootJacobianNumerical`` — the finite-difference cross-check
  (bumps the pseudo-root and re-evolves), used by the C++ test-suite to
  validate the analytic versions.

The ``Matrix`` type is numpy 2-D float64 throughout, matching the C++
``Matrix`` in/out parameters (the ``B`` argument is mutated in place).
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.models.marketmodels.driftcomputation.lmm_drift_calculator import (
    LMMDriftCalculator,
)

if TYPE_CHECKING:
    from pquantlib.math.array import Array
    from pquantlib.math.matrix import Matrix


class RatePseudoRootJacobianNumerical:
    """Finite-difference Jacobian of the one-step log-Euler evolution.

    # C++ parity: RatePseudoRootJacobianNumerical.
    """

    def __init__(
        self,
        pseudo_root: Matrix,
        alive_index: int,
        numeraire: int,
        taus: list[float],
        pseudo_bumps: list[Matrix],
        displacements: list[float],
    ) -> None:
        # C++ parity: RatePseudoRootJacobianNumerical ctor.
        self._pseudo_root = np.array(pseudo_root, dtype=np.float64)
        self._alive_index = alive_index
        self._taus = list(taus)
        self._displacements = list(displacements)
        self._number_bumps = len(pseudo_bumps)
        self._factors = self._pseudo_root.shape[1]
        number_rates = len(taus)
        self._drifts = [0.0] * number_rates
        self._bumped_rates = [0.0] * number_rates

        qassert.require(
            self._pseudo_root.shape[0] == number_rates,
            "pseudoRoot_.rows()<> taus.size()",
        )
        qassert.require(
            len(self._displacements) == number_rates,
            "displacements_.size()<> taus.size()",
        )

        self._pseudo_bumped: list[Matrix] = []
        self._drifts_computers: list[LMMDriftCalculator] = []
        for i, bump in enumerate(pseudo_bumps):
            b = np.asarray(bump, dtype=np.float64)
            qassert.require(
                b.shape[0] == number_rates,
                f"pseudoBumps[i].rows()<> taus.size() with i ={i}",
            )
            qassert.require(
                b.shape[1] == self._factors,
                f"pseudoBumps[i].columns()<> factors with i = {i}",
            )
            pseudo = self._pseudo_root + b
            self._pseudo_bumped.append(pseudo)
            self._drifts_computers.append(
                LMMDriftCalculator(
                    pseudo, displacements, taus, numeraire, alive_index
                )
            )

    def get_bumps(
        self,
        old_rates: list[float],
        one_step_dfs: list[float],
        new_rates: list[float],
        gaussians: list[float],
        b_out: Matrix,  # C++ parity: Matrix& B (mutated in place)
    ) -> None:
        # C++ parity: RatePseudoRootJacobianNumerical::getBumps.
        number_rates = len(self._taus)
        qassert.require(b_out.shape[0] == self._number_bumps, "B.rows()<> numberBumps_")
        qassert.require(
            b_out.shape[1] == number_rates, "B.columns()<> number of rates"
        )

        for i in range(self._number_bumps):
            pseudo = self._pseudo_bumped[i]
            self._drifts_computers[i].compute(list(old_rates), self._drifts)

            for j in range(self._alive_index):
                b_out[i][j] = 0.0

            for j in range(self._alive_index, number_rates):
                acc = ieee.log(old_rates[j] + self._displacements[j])
                for k in range(self._factors):
                    acc += -0.5 * pseudo[j][k] * pseudo[j][k]
                acc += self._drifts[j]
                for k in range(self._factors):
                    acc += pseudo[j][k] * gaussians[k]
                val = ieee.exp(acc) - self._displacements[j]
                self._bumped_rates[j] = val
                b_out[i][j] = val - new_rates[j]


@lru_cache
def _not_below_diagonal(size: int) -> npt.NDArray[np.bool_]:
    return np.triu(np.ones((size, size), dtype=np.bool_))


def _all_derivatives(
    pseudo_root: Matrix,
    alive: int,
    taus: Array,
    displacements: Array,
    old_rates: list[float],
    discount_ratios: list[float],
    new_rates: list[float],
    gaussians: list[float],
) -> Array:
    """By rate the derivatives of the new rate with respect to the elements of the pseudo-root.

    What ``getBumps`` of the two analytic classes of C++ has in common.
    """
    number_rates, factors = pseudo_root.shape
    result = np.zeros((number_rates, number_rates, factors), dtype=np.float64)
    pr = pseudo_root[alive:]
    tau = taus[alive:]
    d = displacements[alive:]
    new = np.array(new_rates[alive:], dtype=np.float64)
    ratios = (np.array(old_rates[alive:], dtype=np.float64) + d) * np.array(
        discount_ratios[alive + 1 : number_rates + 1], dtype=np.float64
    )
    e = np.zeros_like(pr)
    np.add.accumulate(ratios[:-1, np.newaxis] * pr[:-1], axis=0, out=e[1:])

    below = np.multiply.outer(new, ratios) * tau
    below[_not_below_diagonal(len(tau))] = 0.0
    alive_rates = below[:, :, np.newaxis] * pr[:, np.newaxis, :]

    # GG don't seem to have the 2, this term is miniscule in any case
    diagonal = (2.0 * ratios * tau)[:, np.newaxis] * pr
    diagonal -= pr
    diagonal += e * tau[:, np.newaxis]
    diagonal += np.array(gaussians[:factors], dtype=np.float64)
    diagonal *= (new + d)[:, np.newaxis]
    indices = np.arange(len(tau))
    alive_rates[indices, indices] = diagonal
    result[alive:, alive:] = alive_rates
    return result


class RatePseudoRootJacobian:
    """Analytic Jacobian contracted against pseudo-root bumps.

    # C++ parity: RatePseudoRootJacobian.
    """

    def __init__(
        self,
        pseudo_root: Matrix,
        alive_index: int,
        numeraire: int,
        taus: list[float],
        pseudo_bumps: list[Matrix],
        displacements: list[float],
    ) -> None:
        # C++ parity: RatePseudoRootJacobian ctor.
        self._pseudo_root = np.array(pseudo_root, dtype=np.float64)
        self._alive_index = alive_index
        self._taus = list(taus)
        self._pseudo_bumps = [np.array(b, dtype=np.float64) for b in pseudo_bumps]
        self._displacements = list(displacements)
        self._number_bumps = len(pseudo_bumps)
        self._factors = self._pseudo_root.shape[1]
        number_rates = len(taus)

        qassert.require(
            alive_index == numeraire,
            "we can do only do discretely compounding MM acount so aliveIndex "
            "must equal numeraire",
        )
        qassert.require(
            self._pseudo_root.shape[0] == number_rates,
            "pseudoRoot_.rows()<> taus.size()",
        )
        qassert.require(
            len(self._displacements) == number_rates,
            "displacements_.size()<> taus.size()",
        )
        for i, b in enumerate(self._pseudo_bumps):
            qassert.require(
                b.shape[0] == number_rates,
                f"pseudoBumps[i].rows()<> taus.size() with i ={i}",
            )
            qassert.require(
                b.shape[1] == self._factors,
                f"pseudoBumps[i].columns()<> factors with i = {i}",
            )

        self._tau_array = np.array(taus, dtype=np.float64)
        self._displacement_array = np.array(displacements, dtype=np.float64)
        # By bump the elements in C++'s order of the sum.
        self._bump_elements = np.array(
            [b[alive_index:].ravel() for b in self._pseudo_bumps], dtype=np.float64
        ).reshape(self._number_bumps, -1)

    def get_bumps(
        self,
        old_rates: list[float],
        discount_ratios: list[float],
        new_rates: list[float],
        gaussians: list[float],
        b_out: Matrix,  # C++ parity: Matrix& B (mutated in place)
    ) -> None:
        # C++ parity: RatePseudoRootJacobian::getBumps.
        number_rates = len(self._taus)
        alive = self._alive_index
        qassert.require(
            b_out.shape[0] == self._number_bumps,
            f"we need B.rows() which is {b_out.shape[0]} to equal numberBumps_ "
            f"which is {self._number_bumps}",
        )
        qassert.require(
            b_out.shape[1] == number_rates,
            f"we need B.columns() which is {b_out.shape[1]} to equal numberRates "
            f"which is {number_rates}",
        )
        derivatives = _all_derivatives(
            self._pseudo_root,
            alive,
            self._tau_array,
            self._displacement_array,
            old_rates,
            discount_ratios,
            new_rates,
            gaussians,
        )[alive:, alive:]
        elements = derivatives.reshape(number_rates - alive, -1)
        b_out[:, :alive] = 0.0
        # The sums over the elements from the first to the last.
        terms = self._bump_elements[:, np.newaxis, :] * elements
        b_out[:, alive:] = np.add.accumulate(terms, axis=2)[:, :, -1]


class RatePseudoRootJacobianAllElements:
    """Full element-wise Jacobian (one ``Matrix`` per rate).

    # C++ parity: RatePseudoRootJacobianAllElements.
    """

    def __init__(
        self,
        pseudo_root: Matrix,
        alive_index: int,
        numeraire: int,
        taus: list[float],
        displacements: list[float],
    ) -> None:
        # C++ parity: RatePseudoRootJacobianAllElements ctor.
        self._pseudo_root = np.array(pseudo_root, dtype=np.float64)
        self._alive_index = alive_index
        self._taus = list(taus)
        self._displacements = list(displacements)
        self._factors = self._pseudo_root.shape[1]
        number_rates = len(taus)

        qassert.require(
            alive_index == numeraire,
            "we can do only do discretely compounding MM acount so aliveIndex "
            "must equal numeraire",
        )
        qassert.require(
            self._pseudo_root.shape[0] == number_rates,
            "pseudoRoot_.rows()<> taus.size()",
        )
        qassert.require(
            len(self._displacements) == number_rates,
            "displacements_.size()<> taus.size()",
        )

        self._tau_array = np.array(taus, dtype=np.float64)
        self._displacement_array = np.array(displacements, dtype=np.float64)

    def get_bumps(
        self,
        old_rates: list[float],
        discount_ratios: list[float],
        new_rates: list[float],
        gaussians: list[float],
        b_out: list[Matrix] | Array,  # C++ parity: std::vector<Matrix>& B (one per rate)
    ) -> None:
        # C++ parity: RatePseudoRootJacobianAllElements::getBumps.
        number_rates = len(self._taus)
        qassert.require(
            len(b_out) == number_rates,
            f"we need B.size() which is {len(b_out)} to equal numberRates which "
            f"is {number_rates}",
        )
        for b in b_out:
            qassert.require(
                b.shape[1] == self._factors and b.shape[0] == number_rates,
                "B[j] must be (numberRates, factors)",
            )
        derivatives = _all_derivatives(
            self._pseudo_root,
            self._alive_index,
            self._tau_array,
            self._displacement_array,
            old_rates,
            discount_ratios,
            new_rates,
            gaussians,
        )
        for b, derivatives_of_rate in zip(b_out, derivatives, strict=True):
            b[:] = derivatives_of_rate
