"""Solving with the derivative operators along either direction, also where a pivot is zero, against C++."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.first_derivative_op import FirstDerivativeOp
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
