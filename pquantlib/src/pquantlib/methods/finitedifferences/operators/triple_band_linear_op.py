"""TripleBandLinearOp — general triple-band linear operator on a FD grid.

# C++ parity: ql/methods/finitedifferences/operators/triplebandlinearop.{hpp,cpp}
# (v1.44.1).

A triple-band operator stores three per-node coefficients
(``lower``, ``diag``, ``upper``) plus per-node neighbor indices
(``i0`` = the "lower" neighbour, ``i2`` = the "upper" neighbour).
``apply`` does ``out[i] = lower[i]*r[i0[i]] + diag[i]*r[i] +
upper[i]*r[i2[i]]``.

For the **1-D** case (the only case exercised in L5-D), neighbour
indices are ``i0[i] = max(0, i-1)`` and ``i2[i] = min(N-1, i+1)``;
the reverse-index permutation is the identity.

The Python implementation is built directly on numpy / scipy.sparse:
``apply`` uses numpy fancy-indexing, and ``solve_splitting`` uses the
classic Thomas tridiagonal algorithm driven along ``reverse_index``, so
it solves along any direction of a multi-D layout exactly as C++ does.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.sparse import (  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
    csr_matrix,
)

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op import FdmLinearOp
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import (
    FdmLinearOpLayout,
)

# Integer index array (separate from the float-Array alias).
_IntArray = npt.NDArray[np.int64]


class TripleBandLinearOp(FdmLinearOp):
    """Triple-band linear operator.

    # C++ parity: ``class TripleBandLinearOp : public FdmLinearOp``.
    """

    def __init__(self, direction: int, mesher: FdmMesher) -> None:
        self._direction: int = direction
        self._mesher: FdmMesher = mesher
        layout = mesher.layout()
        n = layout.size()
        self._i0: _IntArray = np.zeros(n, dtype=np.int64)
        self._i2: _IntArray = np.zeros(n, dtype=np.int64)
        self._reverse_index: _IntArray = np.zeros(n, dtype=np.int64)
        self._lower: Array = np.zeros(n, dtype=np.float64)
        self._diag: Array = np.zeros(n, dtype=np.float64)
        self._upper: Array = np.zeros(n, dtype=np.float64)

        # reverseIndex_ orders the flat grid so that walking it visits
        # every line along ``direction`` contiguously — that is what makes
        # the Thomas sweep in ``solve_splitting`` a per-line tridiagonal
        # solve. C++ builds it by swapping axis 0 with ``direction`` in
        # the dim vector, taking the resulting spacing, swapping the same
        # two entries back, and using that as an alternative stride set.
        #
        # # C++ parity: TripleBandLinearOp::TripleBandLinearOp
        # (triplebandlinearop.cpp) — std::iter_swap on dim then on spacing.
        new_dim = list(layout.dim())
        new_dim[0], new_dim[direction] = new_dim[direction], new_dim[0]
        new_spacing = list(FdmLinearOpLayout(tuple(new_dim)).spacing())
        new_spacing[0], new_spacing[direction] = new_spacing[direction], new_spacing[0]

        for iter_ in layout.iter():
            i = iter_.index
            self._i0[i] = layout.neighbourhood(iter_, direction, -1)
            self._i2[i] = layout.neighbourhood(iter_, direction, +1)
            new_index = sum(c * s for c, s in zip(iter_.coordinates, new_spacing, strict=True))
            self._reverse_index[new_index] = i

    def _like(self) -> TripleBandLinearOp:
        """A zero-banded operator sharing this one's structural arrays.

        ``i0`` / ``i2`` / ``reverseIndex`` depend only on ``(direction,
        mesher)``, so the derived operators C++ builds by value
        (``mult`` / ``multR`` / ``add``) can reuse them instead of
        re-running the O(N) layout walk. The arrays are never mutated
        after construction, so sharing them is safe.
        """
        other = object.__new__(type(self))
        other._direction = self._direction
        other._mesher = self._mesher
        other._i0 = self._i0
        other._i2 = self._i2
        other._reverse_index = self._reverse_index
        n = self._i0.shape[0]
        other._lower = np.zeros(n, dtype=np.float64)
        other._diag = np.zeros(n, dtype=np.float64)
        other._upper = np.zeros(n, dtype=np.float64)
        return other

    # --- mutating arithmetic builders ----------------------------------

    def axpyb(
        self,
        a: Array | None,
        x: TripleBandLinearOp | None,
        y: TripleBandLinearOp,
        b: Array | None,
    ) -> None:
        """In-place set ``self <- a*x + y + b`` on each band.

        # C++ parity: ``TripleBandLinearOp::axpyb`` —
        # ``diag = y.diag + a*x.diag + b``, ``lower = y.lower + a*x.lower``,
        # ``upper = y.upper + a*x.upper``. Empty ``a`` means skip the
        # ``a*x`` term; empty ``b`` means skip the bias.
        """
        y_diag = y._diag
        y_lower = y._lower
        y_upper = y._upper

        # Start from y.
        diag = y_diag.copy()
        lower = y_lower.copy()
        upper = y_upper.copy()

        if a is not None and x is not None:
            a_arr = np.asarray(a, dtype=np.float64)
            if a_arr.size == 1:
                s = float(a_arr.flat[0])
                diag += s * x._diag
                lower += s * x._lower
                upper += s * x._upper
            else:
                diag += a_arr * x._diag
                lower += a_arr * x._lower
                upper += a_arr * x._upper

        if b is not None:
            b_arr = np.asarray(b, dtype=np.float64)
            if b_arr.size == 1:
                diag += float(b_arr.flat[0])
            else:
                diag += b_arr

        self._diag = diag
        self._lower = lower
        self._upper = upper

    def mult(self, u: Array) -> TripleBandLinearOp:
        """Return ``diag(u) @ self`` — pointwise multiplication of each band.

        # C++ parity: ``TripleBandLinearOp::mult(const Array&)`` —
        # interprets ``u`` as a diagonal matrix multiplied on the LEFT
        # (each row of the operator scales by ``u[i]``).
        """
        u_arr = np.asarray(u, dtype=np.float64)
        result = self._like()
        result._lower = self._lower * u_arr
        result._diag = self._diag * u_arr
        result._upper = self._upper * u_arr
        return result

    def mult_r(self, u: Array) -> TripleBandLinearOp:
        """Return ``self @ diag(u)`` — ``u`` as a diagonal matrix on the RIGHT.

        # C++ parity: ``TripleBandLinearOp::multR(const Array&)``. Note
        # C++ scales the bands with the *flat* neighbours ``u[i-1]`` /
        # ``u[i+1]`` (falling back to 1.0 at the two flat ends), **not**
        # with ``u[i0[i]]`` / ``u[i2[i]]``. Ported verbatim.
        """
        u_arr = np.asarray(u, dtype=np.float64)
        size = self._mesher.layout().size()
        qassert.require(u_arr.size == size, "inconsistent size of rhs")
        result = self._like()
        sm1 = np.empty(size, dtype=np.float64)
        sm1[0] = 1.0
        sm1[1:] = u_arr[:-1]
        sp1 = np.empty(size, dtype=np.float64)
        sp1[-1] = 1.0
        sp1[:-1] = u_arr[1:]
        result._lower = self._lower * sm1
        result._diag = self._diag * u_arr
        result._upper = self._upper * sp1
        return result

    def add(self, other: TripleBandLinearOp | Array) -> TripleBandLinearOp:
        """Return ``self + other`` (band-wise sum, or self with diag offset).

        # C++ parity: two overloads — ``add(TripleBandLinearOp)`` and
        # ``add(Array)`` (the latter adds to the diagonal only).
        """
        result = self._like()
        if isinstance(other, TripleBandLinearOp):
            result._lower = self._lower + other._lower
            result._diag = self._diag + other._diag
            result._upper = self._upper + other._upper
        else:
            arr = np.asarray(other, dtype=np.float64)
            result._lower = self._lower.copy()
            result._upper = self._upper.copy()
            result._diag = self._diag + arr
        return result

    # --- FdmLinearOp overrides -----------------------------------------

    def apply(self, r: Array) -> Array:
        """Triple-band matrix-vector product.

        # C++ parity: ``apply`` —
        # ``out[i] = r[i0[i]]*lower[i] + r[i]*diag[i] + r[i2[i]]*upper[i]``.
        """
        qassert.require(
            r.size == self._mesher.layout().size(),
            "inconsistent length of r",
        )
        return r[self._i0] * self._lower + r * self._diag + r[self._i2] * self._upper

    def to_matrix(self) -> csr_matrix:
        """Return the operator as a sparse CSR matrix.

        # C++ parity: ``TripleBandLinearOp::toMatrix`` —
        # ``M[i, i0[i]] += lower[i]; M[i, i] += diag[i];
        # M[i, i2[i]] += upper[i]``. Note ``+=`` because boundary
        # nodes can map both neighbours back to themselves.
        """
        n = self._mesher.layout().size()
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for i in range(n):
            rows.append(i)
            cols.append(int(self._i0[i]))
            vals.append(float(self._lower[i]))
            rows.append(i)
            cols.append(i)
            vals.append(float(self._diag[i]))
            rows.append(i)
            cols.append(int(self._i2[i]))
            vals.append(float(self._upper[i]))
        # Use sum_duplicates semantics so boundary self-loops accumulate.
        return csr_matrix((vals, (rows, cols)), shape=(n, n))

    # --- splitting solve ------------------------------------------------

    def solve_splitting(self, r: Array, a: float, b: float = 1.0) -> Array:
        """Solve ``(b * I + a * L) x = r`` via the Thomas algorithm.

        # C++ parity: ``TripleBandLinearOp::solve_splitting(r, a, b)``.

        The Thomas algorithm is a classical tridiagonal direct solver
        in O(N) time. This is the C++ in-place variant: the sweep runs
        along ``reverse_index``, which is the identity in 1-D and the
        direction-ordered permutation of the layout otherwise, so the
        same code solves along any direction.

        The lines along the direction are independent of each other, as the
        bands are zero at their ends: many of them are solved side by side,
        with the same operations for each number as in C++.
        """
        qassert.require(
            r.size == self._mesher.layout().size(),
            "inconsistent size of rhs",
        )

        order = self._reverse_index
        lower = self._lower[order]
        diag = self._diag[order]
        upper = self._upper[order]
        rhs = r[order]
        length = self._mesher.layout().dim()[self._direction]
        solution: Array | None = None
        if r.size // length > _MANY_LINES and not lower[::length].any() and not upper[length - 1 :: length].any():
            solution = _solve_lines(lower, diag, upper, rhs, a, b, length)
        if solution is None:
            solution = _solve_one_by_one(lower, diag, upper, rhs, a, b)
        ret_val: Array = np.empty(r.size, dtype=np.float64)
        ret_val[order] = solution
        return ret_val


# From about this number of lines on it is faster to solve all of them side by side.
_MANY_LINES = 16


def _solve_one_by_one(lower: Array, diag: Array, upper: Array, rhs: Array, a: float, b: float) -> Array:
    """The sweep of C++. Plain numbers are much faster here than the elements of an array."""
    first_diag, *other_diag = diag.tolist()
    first_rhs, *other_rhs = rhs.tolist()
    with np.errstate(all="ignore"):
        a_lower = (a * lower).tolist()
        a_upper = (a * upper).tolist()
    bet = a * first_diag + b
    qassert.require(bet != 0.0, "division by zero")
    bet = 1.0 / bet
    x = first_rhs * bet
    solution = [x]
    factors: list[float] = []
    for au, al, low, d, value in zip(
        a_upper[:-1], a_lower[1:], lower.tolist()[1:], other_diag, other_rhs, strict=True
    ):
        factor = au * bet
        bet = b + a * (d - factor * low)
        if bet == 0.0:
            qassert.fail("division by zero")
        bet = 1.0 / bet
        x = (value - al * x) * bet
        factors.append(factor)
        solution.append(x)
    for j in range(len(factors) - 1, -1, -1):
        x = solution[j] - factors[j] * x
        solution[j] = x
    return np.array(solution, dtype=np.float64)


def _solve_lines(
    lower: Array, diag: Array, upper: Array, rhs: Array, a: float, b: float, length: int
) -> Array | None:
    """The same for lines that do not depend on each other, all at once. ``None`` if a number is not finite."""
    with np.errstate(all="ignore"):
        lines = (-1, length)
        low = lower.reshape(lines).T
        a_lower = a * low
        a_upper = a * upper.reshape(lines).T
        d = diag.reshape(lines).T
        x = rhs.reshape(lines).T.copy()
        factors = np.empty_like(x)
        pivots = np.empty_like(x)
        pivots[0] = a * d[0] + b
        bet = 1.0 / pivots[0]
        x[0] *= bet
        for j in range(1, length):
            factors[j] = a_upper[j - 1] * bet
            pivots[j] = b + a * (d[j] - factors[j] * low[j])
            bet = 1.0 / pivots[j]
            x[j] = (x[j] - a_lower[j] * x[j - 1]) * bet
        for j in range(length - 2, -1, -1):
            x[j] -= factors[j + 1] * x[j + 1]
        return x.T.ravel() if pivots.all() and np.isfinite(x).all() else None


__all__ = ["TripleBandLinearOp"]
