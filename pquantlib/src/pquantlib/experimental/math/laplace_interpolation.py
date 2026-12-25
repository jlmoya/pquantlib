"""LaplaceInterpolation — Laplace-equation in-filling of missing grid values.

# C++ parity: ql/experimental/math/laplaceinterpolation.{hpp,cpp} @ v1.43.

Reconstruction of missing values on an arbitrary-dimensional (``n >= 1``),
possibly non-equidistant grid by solving the discrete Laplace equation
``laplacian(u) = 0`` with the known values held fixed (Numerical Recipes, 3rd
ed., ch. 3.8). For ``n = 1`` this reduces to linear interpolation with flat
extrapolation.

The solver stops at a relative error of 1e-6 by default, so the result depends
on the order of the unknowns (that of :class:`FdmLinearOpLayout`, first
dimension fastest), on the first guess and on the stopping rule. They are
therefore those of C++, and so is the :class:`BiCGstab` solver.

Missing values are encoded as ``math.nan`` (the pquantlib representation of the
C++ ``Null<Real>`` sentinel for numeric grids, as used throughout the FD
meshers), both in the value function and in the matrix-convenience overload.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.matrixutilities.bicgstab import BiCGstab
from pquantlib.math.matrixutilities.sparse_matrix import prod
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.predefined_1d_mesher import Predefined1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import FdmLinearOpLayout
from pquantlib.methods.finitedifferences.operators.second_derivative_op import SecondDerivativeOp


def _is_null(v: float) -> bool:
    # C++ parity: ``Null<Real>()`` is represented as NaN for numeric grids.
    return math.isnan(v)


def _laplace_operator(mesher: FdmMesherComposite) -> csr_matrix:
    """The sum of the second derivatives in all directions."""
    op = cast("Any", SecondDerivativeOp(0, mesher).to_matrix())
    for direction in range(1, len(mesher.layout().dim())):
        op = op + SecondDerivativeOp(direction, mesher).to_matrix()
    return cast("csr_matrix", op.tocsr())


class LaplaceInterpolation:
    """Laplace-equation reconstruction of missing values on an n-D grid.

    :param y: value function ``y(coordinates) -> float``; NaN for missing entries.
    :param x: per-dimension coordinate vectors. Dimensions with a single
        coordinate are projected out (treated as degenerate).
    :param rel_tol: relative tolerance for the Bi-CG-Stab solve.
    :param max_iter_multiplier: iteration cap is ``max_iter_multiplier * N``.
    """

    __slots__ = ("_coordinate_included", "_interpolated", "_layout", "_x", "_y")

    def __init__(
        self,
        y: Callable[[Sequence[int]], float],
        x: Sequence[Sequence[float]],
        rel_tol: float = 1e-6,
        max_iter_multiplier: int = 10,
    ) -> None:
        # C++ parity: laplaceinterpolation.cpp:39-196.
        self._y = y
        self._x = [list(xi) for xi in x]
        self._coordinate_included = [len(xi) > 1 for xi in self._x]
        self._layout: FdmLinearOpLayout | None = None
        self._interpolated: Array = np.zeros(0)

        meshers = [Predefined1dMesher(xi) for xi in self._x if len(xi) > 1]
        if not meshers:
            return
        mesher = FdmMesherComposite(*meshers)
        self._layout = layout = mesher.layout()

        rows, rhs, guess = self._system(mesher)
        n = layout.size()
        row_starts = np.cumsum([0, *(len(row) for row in rows)])
        g = csr_matrix(
            (
                [value for row in rows for value in row.values()],
                [column for row in rows for column in row],
                row_starts,
            ),
            shape=(n, n),
        )
        self._interpolated = (
            BiCGstab(lambda v: prod(g, v), max_iter_multiplier * n, rel_tol).solve(rhs, guess).x
        )

    # ---- coordinate plumbing ----

    def _projected_coordinates(self, coordinates: Sequence[int]) -> list[int]:
        return [c for c, inc in zip(coordinates, self._coordinate_included, strict=True) if inc]

    def _full_coordinates(self, projected_coordinates: Sequence[int]) -> list[int]:
        rest = iter(projected_coordinates)
        return [next(rest) if inc else 0 for inc in self._coordinate_included]

    # ---- system assembly ----

    def _system(self, mesher: FdmMesherComposite) -> tuple[list[dict[int, float]], Array, Array]:
        """The rows of the matrix, the right-hand side and the first guess."""
        op = cast("Any", _laplace_operator(mesher))
        layout = mesher.layout()
        n = layout.size()
        rows: list[dict[int, float]] = []
        rhs = np.zeros(n, dtype=np.float64)
        guess = np.zeros(n, dtype=np.float64)
        last_value = 0.0
        for position in layout.iter():
            count = position.index
            value = self._y(self._full_coordinates(position.coordinates))
            if _is_null(value):
                row = self._corner_row(mesher, position.coordinates)
                if row is None:
                    begin, end = op.indptr[count], op.indptr[count + 1]
                    row = {
                        int(j): float(v)
                        for j, v in zip(op.indices[begin:end], op.data[begin:end], strict=True)
                    }
            else:
                row = {count: 1.0}
                rhs[count] = last_value = value
            guess[count] = last_value
            rows.append(row)
        return rows, rhs, guess

    @staticmethod
    def _corner_row(mesher: FdmMesherComposite, coordinates: Sequence[int]) -> dict[int, float] | None:
        """The equation of a corner, where the operator is zero; None elsewhere.

        # C++ parity: it generalizes eq 3.8.6 of Numerical Recipes, 3rd ed.
        """
        layout = mesher.layout()
        dim = layout.dim()
        h: list[float] = []
        neighbour: list[int] = []
        for d, m in enumerate(mesher.get_fdm_1d_meshers()):
            if coordinates[d] == 0:
                h.append(m.dplus(0))
                neighbour.append(1)
            elif coordinates[d] == dim[d] - 1:
                h.append(m.dminus(dim[d] - 1))
                neighbour.append(dim[d] - 2)
            else:
                return None
        sum_h = 0.0
        for hi in h:
            sum_h += hi
        row: dict[int, float] = {}
        for j in range(len(dim)):
            coord_j = list(coordinates)
            coord_j[j] = neighbour[j]
            weight = 0.0
            for i, hi in enumerate(h):
                if i != j:
                    weight += hi
            row[layout.index(coord_j)] = -(1.0 if len(dim) == 1 else weight / sum_h)
        row[layout.index(tuple(coordinates))] = 1.0
        return row

    # ---- query ----

    def __call__(self, coordinates: Sequence[int]) -> float:
        """Interpolated value at ``coordinates`` (full, un-projected)."""
        # C++ parity: laplaceinterpolation.cpp:219-233.
        qassert.require(
            len(coordinates) == len(self._x),
            f"LaplaceInterpolation::operator(): expected {len(self._x)} coordinates, "
            f"got {len(coordinates)}",
        )
        if self._layout is None:
            val = self._y(list(coordinates))
            return 0.0 if _is_null(val) else val
        return float(self._interpolated[self._layout.index(self._projected_coordinates(coordinates))])


def laplace_interpolation(
    matrix: npt.NDArray[np.float64],
    x: Sequence[float] | None = None,
    y: Sequence[float] | None = None,
    rel_tol: float = 1e-6,
    max_iter_multiplier: int = 10,
) -> None:
    """In-fill the NaN entries of ``matrix`` in place.

    If the ``x`` (column) or ``y`` (row) grid is omitted an equidistant grid is
    assumed. Mirrors the C++ free function ``laplaceInterpolation(Matrix&, ...)``.
    """
    n_rows, n_cols = matrix.shape
    y_grid = list(y) if y else [float(i) for i in range(n_rows)]
    x_grid = list(x) if x else [float(i) for i in range(n_cols)]

    interp = LaplaceInterpolation(
        lambda coord: float(matrix[coord[0], coord[1]]),
        [y_grid, x_grid],
        rel_tol,
        max_iter_multiplier,
    )
    for i in range(n_rows):
        for jcol in range(n_cols):
            if _is_null(float(matrix[i, jcol])):
                matrix[i, jcol] = interp([i, jcol])


__all__ = ["LaplaceInterpolation", "laplace_interpolation"]
