"""Solving with the derivative operators along either direction, also where a pivot is zero, against C++."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.methods.finitedifferences.meshers.concentrating_1d_mesher import Concentrating1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.first_derivative_op import FirstDerivativeOp
from pquantlib.methods.finitedifferences.operators.mod_triple_band_linear_op import ModTripleBandLinearOp
from pquantlib.methods.finitedifferences.operators.second_derivative_op import SecondDerivativeOp
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight


@pytest.mark.parametrize(
    "case", load("java/methods/finitedifferences/operators/triple/band/solve")["cases"], ids=lambda c: c["name"]
)
def test_matches_cpp(case: dict[str, Any]) -> None:
    mesher = FdmMesherComposite(Uniform1dMesher(0.0, 1.0, 5), Uniform1dMesher(-1.0, 1.0, 5))
    i = np.arange(mesher.layout().size(), dtype=np.float64)
    rhs = 1.0 + 0.5 * i - 0.03 * i * i
    inputs, expected = case["inputs"], case["expected"]
    operator = FirstDerivativeOp if inputs["derivative"] == "first" else SecondDerivativeOp
    op = operator(inputs["direction"], mesher)
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            op.solve_splitting(rhs, inputs["a"], inputs["b"])
        assert str(refused.value) == expected
        return
    for actual, cpp in zip(op.solve_splitting(rhs, inputs["a"], inputs["b"]), expected, strict=True):
        tight(float(actual), cpp)


@pytest.mark.parametrize("direction", [0, 1])
def test_many_lines_have_the_numbers_of_one(direction: int) -> None:
    meshers = [Concentrating1dMesher(-1.0, 1.0 + i, 20, (0.3, 0.1)) for i in range(2)]
    grid = FdmMesherComposite(*meshers)
    line = FdmMesherComposite(meshers[direction])
    op, op_of_line = SecondDerivativeOp(direction, grid), SecondDerivativeOp(0, line)
    rhs = np.sin(np.arange(400, dtype=np.float64))
    for a, b in ((-0.01, 1.0), (-0.01, 1.0), (0.3, 0.7)):
        solved = np.moveaxis(op.solve_splitting(rhs, a, b).reshape(20, 20), 1 - direction, 1)
        for row, x in zip(np.moveaxis(rhs.reshape(20, 20), 1 - direction, 1), solved, strict=True):
            assert np.array_equal(op_of_line.solve_splitting(row, a, b), x)


def test_coefficients_that_connect_two_lines() -> None:
    n = 100
    op = ModTripleBandLinearOp(
        op=SecondDerivativeOp(0, FdmMesherComposite(Uniform1dMesher(0.0, 1.0, 5), Uniform1dMesher(0.0, 1.0, 20)))
    )
    rhs = np.sin(np.arange(n, dtype=np.float64))
    op.solve_splitting(rhs, -0.01)
    op.set_lower(50, 0.3)
    op.set_upper(49, 0.2)
    lower, diag, upper = (np.array([band(i) for i in range(n)]) for band in (op.lower, op.diag, op.upper))
    matrix = np.eye(n) - 0.01 * (np.diag(lower[1:], -1) + np.diag(diag) + np.diag(upper[:-1], 1))
    for actual, expected in zip(op.solve_splitting(rhs, -0.01), np.linalg.solve(matrix, rhs), strict=True):
        tight(float(actual), float(expected))
