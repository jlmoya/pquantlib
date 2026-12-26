"""The tridiagonal operator.

# C++ parity: test-suite/operators.cpp (v1.44.1). ``testConsistency`` is about the operators of the deprecated
# framework and is in ``pquantlib-helpers/tests/methods/finitedifferences/test_operators.py``.
"""

from __future__ import annotations

import numpy as np

from pquantlib.methods.finitedifferences.tridiagonal_operator import TridiagonalOperator


def test_tridiagonal() -> None:
    n = 8
    t = TridiagonalOperator(n)
    t.set_first_row(1.0, 2.0)
    t.set_mid_rows(0.0, 2.0, 0.0)
    t.set_last_row(2.0, 1.0)

    original = np.ones(n)
    intermediate = t.apply_to(original)

    final = intermediate.copy()
    t.solve_for_into(final, final)
    assert final.tolist() == original.tolist(), "apply_to and solve_for in place"

    final = np.zeros(n)
    rhs = intermediate.copy()
    t.solve_for_into(rhs, final)
    assert rhs.tolist() == intermediate.tolist(), "solve_for_into altered the right-hand side"
    assert final.tolist() == original.tolist(), "apply_to and solve_for_into"

    final = t.solve_for(rhs)
    assert rhs.tolist() == intermediate.tolist(), "solve_for altered the right-hand side"
    assert final.tolist() == original.tolist(), "apply_to and solve_for"

    tolerance = 1e-9
    final = t.sor(rhs, tolerance)
    assert rhs.tolist() == intermediate.tolist(), "sor altered the right-hand side"
    difference = final - original
    assert float(np.sum(difference * difference)) <= tolerance, "apply_to and sor"
