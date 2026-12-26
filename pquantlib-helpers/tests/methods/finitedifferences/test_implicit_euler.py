"""The fully implicit scheme against C++.

Reference: ``migration-harness/cpp/probes/java/library/deprecated_members_probe.cpp``.
"""

from __future__ import annotations

import numpy as np

from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib_helpers.methods.finitedifferences.d_plus_d_minus import DPlusDMinus
from pquantlib_helpers.methods.finitedifferences.d_zero import DZero
from pquantlib_helpers.methods.finitedifferences.implicit_euler import ImplicitEuler
from pquantlib_helpers.methods.finitedifferences.tridiagonal_operator import TridiagonalOperator


def test_two_steps() -> None:
    case = next(c for c in load("java/library/deprecated/members")["cases"] if c["name"] == "old finite differences")
    n, h = case["inputs"]["n"], case["inputs"]["h"]
    second = DPlusDMinus(n, h)
    operator = (
        second.multiply(-0.02).add(DZero(n, h).multiply(0.01)).add(TridiagonalOperator.identity(n).multiply(0.03))
    )
    scheme = ImplicitEuler(operator)
    scheme.set_step(0.1)
    start = np.array([0.0, 0.0, 0.25, 0.5, 0.75, 1.0])
    once = scheme.step(start, 1.0)
    found = {"second": second.apply_to(start), "once": once, "twice": scheme.step(once, 0.9)}
    for name, values in found.items():
        for value, expected in zip(values.tolist(), case["expected"][name], strict=True):
            tolerance.tight(value, expected)
