"""pseudo_sqrt and rank_reduced_sqrt with every salvaging algorithm against C++.

References: migration-harness/references/java/math/matrixutilities/pseudosqrt/salvaging.json
            migration-harness/references/v143/math/pseudosqrt.json, for the edges
Probes:     migration-harness/cpp/probes/java/math/matrixutilities/pseudosqrt_salvaging_probe.cpp
            migration-harness/cpp/probes/v143_math_pseudosqrt/probe.cpp
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.matrix import Matrix
from pquantlib.math.matrixutilities.pseudo_sqrt import SalvagingAlgorithm, pseudo_sqrt, rank_reduced_sqrt
from pquantlib.testing import reference_reader, tolerance

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/math/matrixutilities/pseudosqrt/salvaging")["cases"]
}
_EDGES: list[dict[str, Any]] = reference_reader.load("v143/math/pseudosqrt")["cases"]


def _compute(inputs: dict[str, Any]) -> Matrix:
    m = np.array(inputs["matrix"])
    algorithm = SalvagingAlgorithm(inputs["algorithm"])
    if inputs["function"] == "pseudoSqrt":
        return pseudo_sqrt(m, algorithm)
    return rank_reduced_sqrt(m, inputs["maxRank"], inputs["percentage"], algorithm)


@pytest.mark.parametrize("name", _CASES)
def test_root_matches_cpp(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    if "throws" in expected:
        with pytest.raises(LibraryException):
            _compute(inputs)
        return
    _same(_compute(inputs), expected["matrix"])


@pytest.mark.parametrize("case", _EDGES, ids=lambda c: "-".join(str(v) for v in list(c.values())[:5]))
def test_edges_match_cpp(case: dict[str, Any]) -> None:
    inputs = {**case, "maxRank": case["rank"]}
    if "error" in case:
        with pytest.raises(LibraryException) as caught:
            _compute(inputs)
        assert _without_number(str(caught.value)) == _without_number(case["error"])
        return
    _same(_compute(inputs), case["root"])


def _without_number(message: str) -> str:
    """The message without the digits of an eigenvalue, of which C++ prints another number."""
    return message.split("(-", maxsplit=1)[0]


def _same(root: Matrix, expected: list[list[float | str]]) -> None:
    cpp = np.array(expected, dtype=np.float64)
    assert root.shape == cpp.shape
    for i in range(cpp.shape[0]):
        for j in range(cpp.shape[1]):
            a, e = float(root[i, j]), float(cpp[i, j])
            if math.isnan(e):
                assert math.isnan(a), f"[{i}][{j}]"
            else:
                tolerance.tight(a, e, reason=f"[{i}][{j}]")
