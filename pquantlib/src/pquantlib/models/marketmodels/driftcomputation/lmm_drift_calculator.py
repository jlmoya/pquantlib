"""LMMDriftCalculator — log-normal LIBOR market model drift.

# C++ parity:
# ql/models/marketmodels/driftcomputation/lmmdriftcalculator.{hpp,cpp}
# (v1.42.1).

Computes the per-step drift ``mu * dt`` for the log-normal LIBOR market
model. See Mark Joshi, *Rapid Computation of Drifts in a Reduced Factor
Libor Market Model*, Wilmott Magazine, May 2003.

Two algorithms:

- ``compute_plain`` — no factor reduction; uses the covariance matrix ``C``
  directly (eqs. 2, 4 of ref. [1]).
- ``compute_reduced`` — factor reduction via the pseudo-square-root of the
  covariance matrix (eq. 7 of ref. [1]).

``compute`` dispatches to ``compute_plain`` when the pseudo-root is
full-factor, else ``compute_reduced``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array, inner_product
from pquantlib.math.matrix import Matrix, matrix_product

if TYPE_CHECKING:
    from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState


class LMMDriftCalculator:
    """Drift computation for log-normal LIBOR market models.

    # C++ parity: lmmdriftcalculator.hpp/.cpp LMMDriftCalculator.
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
        self._is_full_factor = self._number_of_factors == self._number_of_rates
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

        self._one_over_taus_column = np.array(self._one_over_taus, dtype=np.float64)[:, np.newaxis]
        self._displacements_column = np.array(self._displacements, dtype=np.float64)[:, np.newaxis]

        # Compute covariance matrix from pseudoroot
        self._c: Matrix = matrix_product(self._pseudo, self._pseudo.T)

        # The matrices as lists of rows, which are faster to read one by one.
        self._pseudo_rows: list[list[float]] = self._pseudo.tolist()
        self._covariance_rows: list[list[float]] = self._c.tolist()

        # Temporary buffer (mutable, reused per call), a mutable member in C++.
        self._tmp = [0.0] * self._number_of_rates

        # Lower / upper extrema for (non-reduced) drift calculation.
        self._downs = [0] * self._number_of_rates
        self._ups = [0] * self._number_of_rates
        for i in range(alive, self._number_of_rates):
            self._downs[i] = min(i + 1, numeraire)
            self._ups[i] = max(i + 1, numeraire)

    def compute(self, arg: LMMCurveState | list[float], drifts: list[float]) -> None:
        """Compute drifts, dispatching plain (full-factor) vs reduced.

        # C++ parity: LMMDriftCalculator::compute.

        ``arg`` is an ``LMMCurveState`` (forward rates pulled via
        ``forward_rates()``) or the forward-rate list directly.
        """
        fwds = self._forwards(arg)
        if self._is_full_factor:
            self.compute_plain(fwds, drifts)
        else:
            self.compute_reduced(fwds, drifts)

    def compute_plain(self, arg: LMMCurveState | list[float], drifts: list[float]) -> None:
        """Drifts without factor reduction (covariance matrix directly).

        # C++ parity: LMMDriftCalculator::computePlain.
        """
        forwards = self._forwards(arg)
        # Precompute forwards factor.
        for i in range(self._alive, self._number_of_rates):
            self._tmp[i] = (forwards[i] + self._displacements[i]) / (
                self._one_over_taus[i] + forwards[i]
            )
        # Compute drifts.
        for i in range(self._alive, self._number_of_rates):
            down = self._downs[i]
            up = self._ups[i]
            total = inner_product(self._tmp[down:up], self._covariance_rows[i][down:up])
            drifts[i] = -total if self._numeraire > i + 1 else total

    def compute_reduced(self, arg: LMMCurveState | list[float], drifts: list[float]) -> None:
        """Drifts with factor reduction (pseudo-square-root).

        # C++ parity: LMMDriftCalculator::computeReduced.
        """
        forwards = self._forwards(arg)
        # Precompute forwards factor.
        for i in range(self._alive, self._number_of_rates):
            self._tmp[i] = (forwards[i] + self._displacements[i]) / (
                self._one_over_taus[i] + forwards[i]
            )

        # 1st step: drift at the numeraire is zero.
        if self._numeraire > 0:
            drifts[self._numeraire - 1] = 0.0

        # The columns of C++'s matrix e_: each is made from the one before and used at once.
        rows = self._pseudo_rows
        # 2nd step: move backward from N-2 down to alive.
        e = [0.0] * self._number_of_factors
        for i in range(self._numeraire - 2, self._alive - 1, -1):
            factor = self._tmp[i + 1]
            e = [x + factor * p for x, p in zip(e, rows[i + 1], strict=True)]
            drift = 0.0
            for x, p in zip(e, rows[i], strict=True):
                drift -= x * p
            drifts[i] = drift

        # 3rd step: move forward from N up to n (excluded).
        e = [0.0] * self._number_of_factors
        for i in range(self._numeraire, self._number_of_rates):
            factor = self._tmp[i]
            e = [x + factor * p for x, p in zip(e, rows[i], strict=True)]
            drifts[i] = inner_product(e, rows[i])

    def compute_paths(self, forwards: Array) -> Array:
        """``compute`` for many paths: ``forwards`` and the drifts have a row for each rate, a column for each path."""
        return self.compute_plain_paths(forwards) if self._is_full_factor else self.compute_reduced_paths(forwards)

    def compute_plain_paths(self, forwards: Array) -> Array:
        """``compute_plain`` for many paths, with the same order of the additions."""
        drifts = np.zeros_like(forwards)
        factors = self._forwards_factors(forwards)
        for i in range(self._alive, self._number_of_rates):
            down = self._downs[i]
            up = self._ups[i]
            if down == up:
                continue
            total = np.add.accumulate(factors[down:up] * self._c[i, down:up, np.newaxis], axis=0)[-1]
            drifts[i] = -total if self._numeraire > i + 1 else total
        return drifts

    def compute_reduced_paths(self, forwards: Array) -> Array:
        """``compute_reduced`` for many paths, with the same order of the additions."""
        drifts = np.zeros_like(forwards)
        factors = self._forwards_factors(forwards)
        columns = self._pseudo[:, :, np.newaxis]
        for rates, shift, sign in (
            (range(self._numeraire - 2, self._alive - 1, -1), 1, -1.0),
            (range(self._numeraire, self._number_of_rates), 0, 1.0),
        ):
            e = np.zeros((self._number_of_factors, forwards.shape[1]))
            for i in rates:
                e += factors[i + shift] * columns[i + shift]
                drifts[i] = sign * np.add.accumulate(e * columns[i], axis=0)[-1]
        return drifts

    def _forwards_factors(self, forwards: Array) -> Array:
        result = np.zeros_like(forwards)
        a = self._alive
        taus = self._one_over_taus_column[a:]
        result[a:] = (forwards[a:] + self._displacements_column[a:]) / (taus + forwards[a:])
        return result

    @staticmethod
    def _forwards(arg: LMMCurveState | list[float]) -> list[float]:
        """Resolve forward rates from a curve state or a plain list.

        # C++ parity: the two ``compute*`` overloads (LMMCurveState vs
        # vector<Rate>) collapse to one Python signature; a curve state is
        # detected by its ``forward_rates()`` accessor.
        """
        if isinstance(arg, list):
            return arg
        return arg.forward_rates()
