"""TripleBandLinearOp — general triple-band linear operator on a FD grid.

# C++ parity: ql/methods/finitedifferences/operators/triplebandlinearop.{hpp,cpp}
# (v1.44.1).

A triple-band operator stores three per-node coefficients
(``lower``, ``diag``, ``upper``) plus per-node neighbor indices
(``i0`` = the "lower" neighbour, ``i2`` = the "upper" neighbour).
``apply`` does ``out[i] = lower[i]*r[i0[i]] + diag[i]*r[i] +
upper[i]*r[i2[i]]``.

In one dimension the neighbour indices are ``i0[i] = max(0, i-1)`` and
``i2[i] = min(N-1, i+1)``; the reverse-index permutation is the identity.

The Python implementation is built directly on numpy / scipy.sparse:
``apply`` uses numpy fancy-indexing, and ``solve_splitting`` uses the
classic Thomas tridiagonal algorithm along any direction of a multi-D
layout, exactly as C++ does.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.sparse import (  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
    csr_matrix,
)

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op import FdmLinearOp
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import (
    FdmLinearOpLayout,
    IntArray,
)

# From so many lines on it is quicker to solve all of them at once.
_MANY_LINES = 16


class _LineFactors(NamedTuple):
    a: float
    b: float
    bands: tuple[Array, Array, Array]
    connected: bool
    a_lower: list[Array]
    temp: list[Array]
    beta: list[Array]


class _OrderedFactors(NamedTuple):
    a: float
    b: float
    bands: tuple[Array, Array, Array]
    a_lower: list[float]
    temp: list[float]
    beta: list[float]


class TripleBandLinearOp(FdmLinearOp):
    """Triple-band linear operator.

    # C++ parity: ``class TripleBandLinearOp : public FdmLinearOp``.
    """

    _factors: _LineFactors | None = None
    _ordered_factors: _OrderedFactors | None = None

    def __init__(self, direction: int, mesher: FdmMesher) -> None:
        self._direction: int = direction
        self._mesher: FdmMesher = mesher
        layout = mesher.layout()
        n = layout.size()
        self._i0: IntArray = layout.neighbours((direction, -1))
        self._i2: IntArray = layout.neighbours((direction, +1))
        self._reverse_index: IntArray = np.empty(n, dtype=np.int64)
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

        new_index = np.zeros(n, dtype=np.int64)
        for d, spacing in enumerate(new_spacing):
            new_index += layout.coordinates(d) * spacing
        self._reverse_index[new_index] = np.arange(n, dtype=np.int64)

    def swap(self, other: TripleBandLinearOp) -> None:
        """Exchange the grid and stencil in place, preserving references to both operators."""
        self._direction, other._direction = other._direction, self._direction
        self._mesher, other._mesher = other._mesher, self._mesher
        self._i0, other._i0 = other._i0, self._i0
        self._i2, other._i2 = other._i2, self._i2
        self._reverse_index, other._reverse_index = other._reverse_index, self._reverse_index
        self._lower, other._lower = other._lower, self._lower
        self._diag, other._diag = other._diag, self._diag
        self._upper, other._upper = other._upper, self._upper
        self._factors, other._factors = other._factors, self._factors
        self._ordered_factors, other._ordered_factors = other._ordered_factors, self._ordered_factors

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

        C++ walks through the whole grid, one line along the direction of the
        operator after the other. The coefficients that would connect two lines
        are zero, so here many lines are solved at the same time, with the same
        operations on each number. Where the result is not finite the order
        matters, for the numbers and for the error.
        """
        layout = self._mesher.layout()
        qassert.require(r.size == layout.size(), "inconsistent size of rhs")
        if layout.size() >= _MANY_LINES * layout.dim()[self._direction]:
            solved = self._solve_lines(r, a, b)
            if solved is not None:
                return solved
        return self._solve_in_order(r, a, b)

    def _across(self, x: Array) -> Array:
        """A row with one number of each line for every point along the direction."""
        layout = self._mesher.layout()
        points, spacing = layout.dim()[self._direction], layout.spacing()[self._direction]
        return x.reshape(-1, points, spacing).swapaxes(0, 1).reshape(points, -1)

    def _line_factors(self, a: float, b: float) -> _LineFactors:
        """The part of the algorithm without the right-hand side, which many steps have in common."""
        bands = (self._lower, self._diag, self._upper)
        factors = self._factors
        if (
            factors is not None
            and (factors.a, factors.b) == (a, b)
            and all(np.array_equal(x, y) for x, y in zip(factors.bands, bands, strict=True))
        ):
            return factors
        lower, diag, upper = (self._across(band) for band in bands)
        a_lower, a_upper = a * lower, a * upper
        temp, beta = np.zeros_like(diag), np.empty_like(diag)
        beta[0] = 1.0 / (a * diag[0] + b)
        for j in range(1, diag.shape[0]):
            temp[j] = a_upper[j - 1] * beta[j - 1]
            beta[j] = 1.0 / (b + a * (diag[j] - temp[j] * lower[j]))
        self._factors = _LineFactors(
            a=a,
            b=b,
            bands=(self._lower.copy(), self._diag.copy(), self._upper.copy()),
            connected=bool(lower[0].any() or upper[-1].any()),
            a_lower=list(a_lower),
            temp=list(temp),
            beta=list(beta),
        )
        return self._factors

    def _solve_lines(self, r: Array, a: float, b: float) -> Array | None:
        """All lines at once; ``None`` if they are connected or the result is not finite."""
        with np.errstate(all="ignore"):
            factors = self._line_factors(a, b)
            if factors.connected:
                return None
            rhs = self._across(r)
            x = np.empty_like(rhs)
            rows = list(x)
            np.multiply(rhs[0], factors.beta[0], out=rows[0])
            for j in range(1, len(rows)):
                row = rows[j]
                np.multiply(factors.a_lower[j], rows[j - 1], out=row)
                np.subtract(rhs[j], row, out=row)
                row *= factors.beta[j]
            for j in range(len(rows) - 2, -1, -1):
                rows[j] -= factors.temp[j + 1] * rows[j + 1]
        if not np.isfinite(x).all():
            return None
        spacing = self._mesher.layout().spacing()[self._direction]
        return x.reshape(len(rows), -1, spacing).swapaxes(0, 1).ravel()

    def _factors_in_order(self, a: float, b: float) -> _OrderedFactors:
        bands = (self._lower, self._diag, self._upper)
        factors = self._ordered_factors
        if (
            factors is not None
            and (factors.a, factors.b) == (a, b)
            and all(np.array_equal(x, y) for x, y in zip(factors.bands, bands, strict=True))
        ):
            return factors
        lower, diag, upper = (np.asarray(x, dtype=np.float64)[self._reverse_index].tolist() for x in bands)
        pivot = a * diag[0] + b
        if pivot == 0.0:
            qassert.fail("division by zero")
        beta_j = 1.0 / pivot
        temp, beta = [0.0], [beta_j]
        for j in range(1, len(diag)):
            temp_j = a * upper[j - 1] * beta_j
            pivot = b + a * (diag[j] - temp_j * lower[j])
            if pivot == 0.0:
                qassert.fail("division by zero")
            beta_j = 1.0 / pivot
            temp.append(temp_j)
            beta.append(beta_j)
        self._ordered_factors = _OrderedFactors(
            a=a,
            b=b,
            bands=(self._lower.copy(), self._diag.copy(), self._upper.copy()),
            a_lower=[a * v for v in lower],
            temp=temp,
            beta=beta,
        )
        return self._ordered_factors

    def _solve_in_order(self, r: Array, a: float, b: float) -> Array:
        factors = self._factors_in_order(a, b)
        order = self._reverse_index
        rhs = np.asarray(r, dtype=np.float64)[order].tolist()
        previous = rhs[0] * factors.beta[0]
        x = [previous]
        for rhs_j, a_lower_j, beta_j in zip(rhs[1:], factors.a_lower[1:], factors.beta[1:], strict=True):
            previous = (rhs_j - a_lower_j * previous) * beta_j
            x.append(previous)
        for j in range(len(x) - 2, -1, -1):
            previous = x[j] - factors.temp[j + 1] * previous
            x[j] = previous
        solved = np.empty(len(x), dtype=np.float64)
        solved[order] = x
        return solved


__all__ = ["TripleBandLinearOp"]
