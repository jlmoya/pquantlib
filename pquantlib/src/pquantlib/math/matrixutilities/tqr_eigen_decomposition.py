"""TqrEigenDecomposition — tridiagonal QR eigen-decomposition with explicit shift.

# C++ parity: ql/math/matrixutilities/tqreigendecomposition.{hpp,cpp} (v1.43).

Eigenvalues (and optionally eigenvectors) of a real symmetric **tridiagonal**
matrix given by its diagonal and sub-diagonal.

**This is not ``scipy.linalg.eigh_tridiagonal``.** The C++ routine is the
Wilkinson/Reinsch implicit-shift QR sweep with QuantLib's own three-way
:class:`EigenVectorCalculation` and three-way :class:`ShiftStrategy`, and its
observable behaviour differs from LAPACK's in ways callers depend on:

* eigenvalues come back **descending** (LAPACK returns them ascending);
* the ``(eigenvalue, eigenvector)`` pairs are sorted lexicographically, so the
  eigenvector breaks ties;
* the first component of every eigenvector is pinned non-negative;
* :attr:`EigenVectorCalculation.ONLY_FIRST_ROW_EIGEN_VECTOR` accumulates a
  single row of the eigenvector matrix — which is all Golub-Welsch needs, and
  is why ``GaussianQuadrature`` asks for it together with
  :attr:`ShiftStrategy.OVERRELAXATION`;
* :meth:`iterations` is part of the public API.

Convergence is decided by ``offDiagIsZero``, an *exact* floating-point equality
test (``|d[k-1]| + |d[k]| == |d[k-1]| + |d[k]| + |e[k]|``). With
:attr:`ShiftStrategy.NO_SHIFT` and a spectrum containing a ``+-lambda`` pair
that test can never become true and the loop does not terminate — the C++ has
the same behaviour, so it is transcribed rather than papered over.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix


class EigenVectorCalculation(Enum):
    """How much of the eigenvector matrix to accumulate.

    # C++ parity: ``TqrEigenDecomposition::EigenVectorCalculation``
    # (tqreigendecomposition.hpp:46-48).
    """

    WITH_EIGEN_VECTOR = "WithEigenVector"
    WITHOUT_EIGEN_VECTOR = "WithoutEigenVector"
    ONLY_FIRST_ROW_EIGEN_VECTOR = "OnlyFirstRowEigenVector"


class ShiftStrategy(Enum):
    """Which shift to subtract before each QR sweep.

    # C++ parity: ``TqrEigenDecomposition::ShiftStrategy``
    # (tqreigendecomposition.hpp:50-52).
    """

    NO_SHIFT = "NoShift"
    OVERRELAXATION = "Overrelaxation"
    CLOSE_EIGEN_VALUE = "CloseEigenValue"


def _off_diag_is_zero(d: list[float], e: list[float], k: int) -> bool:
    """``True`` once ``e[k]`` is negligible against ``d[k-1]`` and ``d[k]``.

    # C++ parity: ``TqrEigenDecomposition::offDiagIsZero`` (tqreigendecomposition.cpp:144-147). See NR for the
    # abort assumption: it is not part of the original Wilkinson algorithm, and it is an exact equality on purpose.
    """
    base = abs(d[k - 1]) + abs(d[k])
    return base == base + abs(e[k])


class TqrEigenDecomposition:
    """Eigen-decomposition of a symmetric tridiagonal matrix.

    # C++ parity: ``class TqrEigenDecomposition``
    # (tqreigendecomposition.hpp:44-70, tqreigendecomposition.cpp:29-140).

    Args:
        diag: the ``n`` diagonal entries.
        sub: the ``n - 1`` sub-diagonal entries.
        calc: how much of the eigenvector matrix to build.
        strategy: which shift to apply.
    """

    __slots__ = ("_d", "_ev", "_iter")

    def __init__(  # noqa: PLR0915
        self,
        diag: Array,
        sub: Array,
        calc: EigenVectorCalculation = EigenVectorCalculation.WITH_EIGEN_VECTOR,
        strategy: ShiftStrategy = ShiftStrategy.CLOSE_EIGEN_VALUE,
    ) -> None:
        # C++ parity: tqreigendecomposition.cpp:29-140.
        sub_arr: Array = np.asarray(sub, dtype=np.float64)
        n = len(diag)

        qassert.require(n == int(sub_arr.shape[0]) + 1, "Wrong dimensions")

        if calc == EigenVectorCalculation.WITH_EIGEN_VECTOR:
            ev_rows = n
        elif calc == EigenVectorCalculation.WITHOUT_EIGEN_VECTOR:
            ev_rows = 0
        else:
            ev_rows = 1

        self._iter: int = 0
        # The loop works on Python's floats, which is much faster than on single elements of an array.
        d: list[float] = np.asarray(diag, dtype=np.float64).tolist()
        e: list[float] = [0.0, *sub_arr.tolist()]
        first_row: list[float] = [1.0] + [0.0] * (n - 1)
        # by eigenvector, so that a rotation takes two rows
        ev: Matrix | None = np.eye(n, dtype=np.float64) if ev_rows > 1 else None

        for k in range(n - 1, 0, -1):
            while not _off_diag_is_zero(d, e, k):
                lo = k - 1
                while lo > 0 and not _off_diag_is_zero(d, e, lo):
                    lo -= 1
                self._iter += 1

                q = d[lo]
                if strategy != ShiftStrategy.NO_SHIFT:
                    # calculated eigenvalue of the 2x2 sub matrix of
                    # [ d[k-1] e[k] ]
                    # [  e[k]  d[k] ]
                    # which is closer to d[k+1].
                    t1 = ieee.sqrt(
                        0.25 * (d[k] * d[k] + d[k - 1] * d[k - 1]) - 0.5 * d[k - 1] * d[k] + e[k] * e[k]
                    )
                    t2 = 0.5 * (d[k] + d[k - 1])
                    lambda_ = t2 + t1 if abs(t2 + t1 - d[k]) < abs(t2 - t1 - d[k]) else t2 - t1

                    if strategy == ShiftStrategy.CLOSE_EIGEN_VALUE:
                        q -= lambda_
                    else:
                        q -= (1.25 if k == n - 1 else 1.0) * lambda_

                # the QR transformation
                sine = 1.0
                cosine = 1.0
                u = 0.0
                for i in range(lo + 1, k + 1):
                    h = cosine * e[i]
                    p = sine * e[i]

                    r = ieee.sqrt(p * p + q * q)
                    e[i - 1] = r
                    if r == 0.0:
                        # recover from underflow
                        d[i - 1] -= u
                        e[lo] = 0.0
                        break
                    sine = p / r
                    cosine = q / r

                    g = d[i - 1] - u
                    t = (d[i] - g) * sine + 2.0 * cosine * h

                    u = sine * t
                    d[i - 1] = g + u
                    q = cosine * t - h

                    if ev is not None:
                        tmp = ev[i - 1].copy()
                        ev[i - 1] = sine * ev[i] + cosine * tmp
                        ev[i] = cosine * ev[i] - sine * tmp
                    else:
                        x, y = first_row[i - 1], first_row[i]
                        first_row[i - 1] = sine * y + cosine * x
                        first_row[i] = cosine * y - sine * x
                else:
                    d[k] -= u
                    e[k] = q
                    e[lo] = 0.0

        # sort (eigenvalues, eigenvectors), code taken from
        # symmetricSchureDecomposition.cpp. ``std::sort`` with
        # ``std::greater<>`` over ``pair<Real, vector<Real>>`` is the same
        # lexicographic descending order as Python's ``sort(reverse=True)``.
        # C++ parity: tqreigendecomposition.cpp:119-139.
        columns: list[list[float]] = [[v] for v in first_row] if ev is None else ev.tolist()
        temp = sorted(zip(d, columns, strict=True), reverse=True) if ev_rows > 0 else []
        self._d: Array = np.array([v for v, _ in temp] if temp else sorted(d, reverse=True), dtype=np.float64)
        self._ev: Matrix = np.zeros((ev_rows, n), dtype=np.float64)
        for i, (_, column) in enumerate(temp):
            # first element is positive
            self._ev[:, i] = (-1.0 if column[0] < 0.0 else 1.0) * np.array(column, dtype=np.float64)

    def eigenvalues(self) -> Array:
        """Eigenvalues in decreasing order.

        # C++ parity: ``eigenvalues()`` (tqreigendecomposition.hpp:59).
        """
        return self._d

    def eigenvectors(self) -> Matrix:
        """Eigenvectors as columns; ``0``, ``1`` or ``n`` rows per ``calc``.

        # C++ parity: ``eigenvectors()`` (tqreigendecomposition.hpp:60).
        """
        return self._ev

    def iterations(self) -> int:
        """Number of QR sweeps performed.

        # C++ parity: ``iterations()`` (tqreigendecomposition.hpp:62).
        """
        return self._iter
