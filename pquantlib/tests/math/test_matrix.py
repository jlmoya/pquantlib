"""inverse and determinant against C++, to the last bit.

Reference: migration-harness/references/v143/math/inverse.json
Probe:     migration-harness/cpp/probes/v143_math_inverse/probe.cpp
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.matrix import determinant, inverse
from pquantlib.testing import reference_reader

_CASES: list[dict[str, Any]] = reference_reader.load("v143/math/inverse")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_inverse_and_determinant_match_cpp(case: dict[str, Any]) -> None:
    m = np.array(case["matrix"], dtype=np.float64)
    if "error" in case:
        with pytest.raises(LibraryException, match=case["error"]):
            inverse(m)
    else:
        assert inverse(m).tolist() == case["inverse"]
    if "determinant" in case:
        assert determinant(m) == case["determinant"]
    else:
        with pytest.raises(LibraryException, match=case["error"]):
            determinant(m)
