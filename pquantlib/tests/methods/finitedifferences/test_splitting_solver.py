"""``TripleBandLinearOp.solve_splitting`` gives the numbers of the sweep of C++, written out here, to the last digit."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.first_derivative_op import FirstDerivativeOp
from pquantlib.methods.finitedifferences.operators.second_derivative_op import SecondDerivativeOp
from pquantlib.methods.finitedifferences.operators.triple_band_linear_op import TripleBandLinearOp


def _operator(sizes: tuple[int, ...], direction: int) -> TripleBandLinearOp:
    mesher = FdmMesherComposite(*(Uniform1dMesher(-1.0, 1.5, size) for size in sizes))
    n = mesher.layout().size()
    rng = np.random.default_rng(3)
    first, second = FirstDerivativeOp(direction, mesher), SecondDerivativeOp(direction, mesher)
    result = first.mult(rng.uniform(-0.05, 0.05, n)).add(second.mult(rng.uniform(0.01, 0.03, n)))
    return result.add(np.full(n, -0.03))


def _as_in_cpp(op: TripleBandLinearOp, order: list[int], r: Array, a: float, b: float) -> list[float]:
    """triplebandlinearop.cpp, ``solve_splitting``."""
    n = len(order)
    matrix = np.array([op.apply(unit) for unit in np.eye(n)]).T
    x, tmp = [0.0] * n, [0.0] * n
    rim1 = order[0]
    bet = a * float(matrix[rim1, rim1]) + b
    qassert.require(bet != 0.0, "division by zero")
    bet = 1.0 / bet
    x[rim1] = float(r[rim1]) * bet
    for j in range(1, n):
        ri = order[j]
        tmp[j] = a * float(matrix[rim1, ri]) * bet
        bet = b + a * (float(matrix[ri, ri]) - tmp[j] * float(matrix[ri, rim1]))
        qassert.require(bet != 0.0, "division by zero")
        bet = 1.0 / bet
        x[ri] = (float(r[ri]) - a * float(matrix[ri, rim1]) * x[rim1]) * bet
        rim1 = ri
    for j in range(n - 2, -1, -1):
        x[order[j]] -= tmp[j + 1] * x[order[j + 1]]
    return x


@pytest.mark.parametrize(
    ("sizes", "direction"), [((60,), 0), ((40, 5), 0), ((40, 5), 1), ((5, 40), 0), ((6, 7, 8), 1), ((6, 7, 8), 2)]
)
def test_solution_is_that_of_the_sweep_of_cpp(sizes: tuple[int, ...], direction: int) -> None:
    op = _operator(sizes, direction)
    grid = np.arange(int(np.prod(sizes))).reshape(sizes[::-1])
    order = np.moveaxis(grid, len(sizes) - 1 - direction, -1).ravel().tolist()
    r = np.random.default_rng(4).uniform(-2.0, 5.0, grid.size)
    for a, b in ((-0.01, 1.0), (-0.3, 1.0), (0.2, 0.7)):
        assert op.solve_splitting(r, a, b).tolist() == _as_in_cpp(op, order, r, a, b)


@pytest.mark.parametrize("sizes", [(10,), (4, 40)])
def test_a_zero_pivot_is_an_error(sizes: tuple[int, ...]) -> None:
    op = _operator(sizes, 0)
    with pytest.raises(LibraryException, match="division by zero"):
        op.solve_splitting(np.ones(int(np.prod(sizes))), 0.0, 0.0)
