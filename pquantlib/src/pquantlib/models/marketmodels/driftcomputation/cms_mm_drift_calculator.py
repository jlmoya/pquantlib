"""CMSMMDriftCalculator — constant-maturity-swap market model drift.

# C++ parity:
# ql/models/marketmodels/driftcomputation/cmsmmdriftcalculator.{hpp,cpp}
# (v1.42.1).

Computes the per-step drift ``mu * dt`` for the constant-maturity-swap market
model (CMS-MM). See Mark Joshi, *Rapid Computation of Drifts in a Reduced
Factor Libor Market Model*, Wilmott Magazine, May 2003. The final bond is the
numeraire; the drift is assembled from the cross-variations ``<Wk, P_j/P_n>``
(``PjPnWk``) and ``<Wk, A_j/P_n>`` (``wkaj``) over the constant-maturity-swap
geometry (each swap spans ``spanning_forwards`` forward rates), then rebased
to a general numeraire (``wkajN``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array, inner_product
from pquantlib.math.matrix import Matrix, matrix_product

if TYPE_CHECKING:
    from pquantlib.models.marketmodels.curvestates.cm_swap_curve_state import (
        CMSwapCurveState,
    )


class CMSMMDriftCalculator:
    """Drift computation for CMS market models.

    # C++ parity: cmsmmdriftcalculator.hpp/.cpp CMSMMDriftCalculator.
    """

    def __init__(
        self,
        pseudo: Matrix,
        displacements: list[float],
        taus: list[float],
        numeraire: int,
        alive: int,
        spanning_fwds: int,
    ) -> None:
        self._pseudo: Matrix = np.array(pseudo, dtype=np.float64)
        self._number_of_rates = len(taus)
        self._number_of_factors = self._pseudo.shape[1]
        self._numeraire = numeraire
        self._alive = alive
        self._displacements = list(displacements)
        self._spanning_fwds = spanning_fwds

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

        # Cross-variation buffers: of each rate the values of all factors.
        self._pjpnwk = [[0.0] * self._number_of_factors for _ in range(self._number_of_rates + 1)]
        self._wkaj = [[0.0] * self._number_of_factors for _ in range(self._number_of_rates)]

    def compute(self, cs: CMSwapCurveState, drifts: list[float]) -> None:
        """Compute the CMS-MM drifts at a CMS curve state.

        # C++ parity: CMSMMDriftCalculator::compute.
        """
        n = self._number_of_rates
        taus = cs.rate_taus()
        span = self._spanning_fwds

        # Compute cross variations (final bond is numeraire).
        wkaj = self._wkaj
        pjpnwk = self._pjpnwk
        rows = self._pseudo_rows
        for j in range(n - 1, self._alive - 1, -1):
            sr = cs.cm_swap_rate(j, span)
            end_index = min(j + span, n)
            third = pjpnwk[end_index]
            factor = cs.cm_swap_annuity(n, j, span) * (sr + self._displacements[j])
            pjpnwk[j] = [
                sr * w + factor * p + x for w, p, x in zip(wkaj[j], rows[j], third, strict=True)
            ]
            if j > self._alive:
                tau = taus[j - 1]
                wkaj[j - 1] = [w + x * tau for w, x in zip(wkaj[j], pjpnwk[j], strict=True)]
                if j + span <= n:
                    tau = taus[end_index - 1]
                    wkaj[j - 1] = [w - x * tau for w, x in zip(wkaj[j - 1], third, strict=True)]

        pn_over_pnum = cs.discount_ratio(n, self._numeraire)
        numeraire_variations = [x * pn_over_pnum for x in pjpnwk[self._numeraire]]

        for j in range(self._alive, n):
            annuity = cs.cm_swap_annuity(self._numeraire, j, span)
            wkajn = [
                w * pn_over_pnum - x * annuity
                for w, x in zip(wkaj[j], numeraire_variations, strict=True)
            ]
            drifts[j] = inner_product(rows[j], wkajn) / -annuity

    def compute_paths(self, rates: Array) -> Array:
        """``compute`` for many paths: the swap rates and the drifts have a row for each rate, a column for each path.

        The curve state of each path is part of the calculation. The order of the additions is the same.
        """
        n = self._number_of_rates
        alive = self._alive
        span = self._spanning_fwds
        taus = self._taus
        paths = rates.shape[1]
        discount_ratios = np.ones((n + 1, paths))
        annuities = np.empty((n - alive, paths))
        annuities[-1] = taus[n - 1]
        wkaj = np.zeros((n - alive, self._number_of_factors, paths))
        pjpnwk = np.zeros((n + 1, self._number_of_factors, paths))
        old_annuity_end_index = n
        for j in range(n - 1, alive - 1, -1):
            k = j - alive
            rate = rates[j]
            annuity = annuities[k]
            end_index = min(j + span, n)
            third = pjpnwk[end_index]
            discount_ratios[j] = discount_ratios[end_index] + rate * annuity
            factor = annuity * (rate + self._displacements[j])
            pjpnwk[j] = rate * wkaj[k] + factor * self._columns[j] + third
            if j == alive:
                break
            wkaj[k - 1] = wkaj[k] + pjpnwk[j] * taus[j - 1]
            if j + span <= n:
                wkaj[k - 1] -= third * taus[end_index - 1]
            annuities[k - 1] = annuity + discount_ratios[j] * taus[j - 1]
            annuity_end_index = min(j + span - 1, n)
            if annuity_end_index < old_annuity_end_index:
                annuities[k - 1] -= discount_ratios[old_annuity_end_index] * taus[old_annuity_end_index - 1]
            old_annuity_end_index = annuity_end_index

        pn_over_pnum = 1.0 / discount_ratios[self._numeraire]
        numeraire_variations = pjpnwk[self._numeraire] * pn_over_pnum
        annuities /= discount_ratios[self._numeraire]
        wkajn = wkaj * pn_over_pnum - numeraire_variations * annuities[:, np.newaxis]
        drifts = np.zeros_like(rates)
        drifts[alive:] = np.add.accumulate(self._columns[alive:] * wkajn, axis=1)[:, -1] / -annuities
        return drifts
