"""In-place swaps of operators on different grids, against QuantLib v1.44.1."""

from __future__ import annotations

import numpy as np

from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.first_derivative_op import FirstDerivativeOp
from pquantlib.methods.finitedifferences.operators.second_order_mixed_derivative_op import (
    SecondOrderMixedDerivativeOp,
)
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight

_CASES = {row["name"]: row for row in load("java/methods/public/methods")["cases"]}


def _grid(m: int, n: int) -> FdmMesherComposite:
    return FdmMesherComposite(Uniform1dMesher(0.0, m - 1.0, m), Uniform1dMesher(0.0, n - 1.0, n))


def test_triple_band_swap() -> None:
    left, right = FirstDerivativeOp(0, _grid(3, 4)), FirstDerivativeOp(1, _grid(5, 3))
    # Fill the cached factors on the original grid.
    left.solve_splitting(np.ones(12), 0.125)
    left.swap(right)
    for name, op in (("left", left), ("right", right)):
        case = _CASES[name]
        v = np.arange(case["inputs"], dtype=np.float64) ** 2
        for key, result in (("first", op.apply(v)), ("solve", op.solve_splitting(v, 0.125))):
            for actual, expected in zip(result, case["expected"][key], strict=True):
                tight(float(actual), expected)


def test_nine_point_swap() -> None:
    left = SecondOrderMixedDerivativeOp(0, 1, _grid(3, 4))
    right = SecondOrderMixedDerivativeOp(1, 0, _grid(5, 3))
    left.swap(right)
    assert (left.d0, left.d1, right.d0, right.d1) == (1, 0, 0, 1)
    for name, op in (("left", left), ("right", right)):
        case = _CASES[name]
        v = np.arange(case["inputs"], dtype=np.float64) ** 2
        for actual, expected in zip(op.apply(v), case["expected"]["mixed"], strict=True):
            tight(float(actual), expected)
