"""qr_decomposition and qr_solve against C++, to the last bit.

Reference: migration-harness/references/v143/math/qr.json
Probe:     migration-harness/cpp/probes/v143_math_qr/probe.cpp
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.matrixutilities.qr_decomposition import qr_decomposition, qr_solve
from pquantlib.testing import reference_reader

_CASES: list[dict[str, Any]] = reference_reader.load("v143/math/qr")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[f"{c['name']}-{c['pivot']}" for c in _CASES])
def test_qr_matches_cpp(case: dict[str, Any]) -> None:
    m = np.array(case["matrix"])
    ipvt, q, r = qr_decomposition(m, case["pivot"])
    assert ipvt == case["ipvt"]
    _same(q, case["q"], "q")
    _same(r, case["r"], "r")
    # the first entry is a placeholder of the probe
    for solution in case["solutions"][1:]:
        b, d = np.array(solution["b"]), np.array(solution["d"], dtype=np.float64)
        if "error" in solution:
            with pytest.raises(LibraryException, match=solution["error"]):
                qr_solve(m, b, case["pivot"], d)
        else:
            _same(qr_solve(m, b, case["pivot"], d), solution["x"], f"x for d={solution['d']}")


def _same(values: Array, expected: list[Any], what: str) -> None:
    np.testing.assert_array_equal(values, np.array(expected, dtype=np.float64), err_msg=what, strict=True)
