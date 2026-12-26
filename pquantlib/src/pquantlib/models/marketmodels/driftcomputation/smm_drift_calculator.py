"""SMMDriftCalculator — coterminal-swap market model drift.

# C++ parity:
# ql/models/marketmodels/driftcomputation/smmdriftcalculator.{hpp,cpp}
# (v1.42.1).

Computes the per-step drift ``mu * dt`` for the coterminal-swap market model
(SMM). See Mark Joshi, Lorenzo Liesch, *Effective Implementation Of Generic
Market Models*. The terminal bond is the reference measure; the drift is
assembled from the cross-variations ``<W(k) | A(j)/P(n)>`` (``wkaj``) and
``<W(k) | P(j)/P(n)>`` (``wkpj``), then rebased to a general numeraire.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array, inner_product
from pquantlib.math.matrix import Matrix, matrix_product

if TYPE_CHECKING:
    from pquantlib.models.marketmodels.curvestates.coterminal_swap_curve_state import (
        CoterminalSwapCurveState,
    )


class SMMDriftCalculator:
    """Drift computation for coterminal-swap market models.

    # C++ parity: smmdriftcalculator.hpp/.cpp SMMDriftCalculator.
    """

    def __init__(
        self,
        pseudo: Matrix,
        displacements: list[float],
        taus: list[float],
        numeraire: int,
        alive: int,
    ) -> None:
        self._pseudo: Matrix = np.array(pseudo, dtype=np.float64)
        self._number_of_rates = len(taus)
        self._number_of_factors = self._pseudo.shape[1]
        self._numeraire = numeraire
        self._alive = alive
        self._displacements = list(displacements)

        # Check requirements
        qassert.require(self._number_of_rates > 0, "Dim out of range")
        qassert.require(
            len(displacements) == self._number_of_rates,
            "Displacements out of range",
        )
        qassert.require(
            self._pseudo.shape[0] == self._number_of_rates,
            "pseudo.rows() not consistent with dim",
        )
        qassert.require(
            0 < self._number_of_factors <= self._number_of_rates,
            "pseudo.rows() not consistent with pseudo.columns()",
        )
        qassert.require(alive < self._number_of_rates, "Alive out of bounds")
        qassert.require(numeraire <= self._number_of_rates, "Numeraire larger than dim")
        qassert.require(numeraire >= alive, "Numeraire smaller than alive")

        # Precompute 1/taus
        self._one_over_taus = [1.0 / t for t in taus]

        # Compute covariance matrix from pseudoroot
        self._c: Matrix = matrix_product(self._pseudo, self._pseudo.T)

        self._pseudo_rows: list[list[float]] = self._pseudo.tolist()

        # By rate the columns of its factors, for many paths.
        self._taus = list(taus)
        self._columns = self._pseudo[:, :, np.newaxis]
        self._displaced_columns = self._columns * np.array(displacements, dtype=np.float64)[:, np.newaxis, np.newaxis]

        # Cross-variation buffers (zero initialization required for the last
        # element): of each rate the values of all factors.
        self._wkaj = [[0.0] * self._number_of_factors for _ in range(self._number_of_rates)]
        self._wkpj = [[0.0] * self._number_of_factors for _ in range(self._number_of_rates + 1)]

    def compute(self, cs: CoterminalSwapCurveState, drifts: list[float]) -> None:
        """Compute the SMM drifts at a coterminal-swap curve state.

        # C++ parity: SMMDriftCalculator::compute.
        """
        n = self._number_of_rates
        sr = cs.coterminal_swap_rates()
        taus = cs.rate_taus()
        annuities = [cs.coterminal_swap_annuity(n, j) for j in range(n)]

        # calculates and stores wkaj_, wkpj_ assuming terminal bond measure
        # (eq 5.4-5.7); last column already zero from construction.
        wkaj = self._wkaj
        wkpj = self._wkpj
        rows = self._pseudo_rows
        for j in range(n - 1, self._alive - 1, -1):
            # < W(k) | P(j)/P(n) >
            annuity = annuities[j]
            rate = sr[j]
            displacement = self._displacements[j]
            wkpj[j] = [
                rate * (p * annuity + w) + p * displacement * annuity
                for p, w in zip(rows[j], wkaj[j], strict=True)
            ]
            if j > self._alive:
                tau = taus[j - 1]
                wkaj[j - 1] = [x * tau + w for x, w in zip(wkpj[j], wkaj[j], strict=True)]

        # change to work for general numeraire
        numeraire_ratio = cs.discount_ratio(n, self._numeraire)
        shift = [x * numeraire_ratio for x in wkpj[self._numeraire]]

        # eq 5.3 (in log coordinates)
        for j in range(self._alive, n):
            annuity = annuities[j]
            shifted = [-w / annuity + x for w, x in zip(wkaj[j], shift, strict=True)]
            drifts[j] = inner_product(shifted, rows[j])

    def compute_paths(self, rates: Array) -> Array:
        """``compute`` for many paths: the swap rates and the drifts have a row for each rate, a column for each path.

        The curve state of each path is part of the calculation. The order of the additions is the same.
        """
        n = self._number_of_rates
        alive = self._alive
        shape = (n - alive, self._number_of_factors, rates.shape[1])
        annuities = np.empty((n - alive, rates.shape[1]))
        wkaj = np.zeros(shape)
        shift: Array | float = 0.0
        annuity: Array | float = self._taus[n - 1]
        for j in range(n - 1, alive - 1, -1):
            k = j - alive
            annuities[k] = annuity
            rate = rates[j]
            discount_ratio = 1.0 + rate * annuity
            wkpj = rate * (self._columns[j] * annuity + wkaj[k]) + self._displaced_columns[j] * annuity
            if j > alive:
                tau = self._taus[j - 1]
                wkaj[k - 1] = wkpj * tau + wkaj[k]
                annuity = annuity + tau * discount_ratio
            if j == self._numeraire:
                shift = wkpj * (1.0 / discount_ratio)

        drifts = np.zeros_like(rates)
        shifted = -wkaj / annuities[:, np.newaxis] + shift
        drifts[alive:] = np.add.accumulate(shifted * self._columns[alive:], axis=1)[:, -1]
        return drifts
