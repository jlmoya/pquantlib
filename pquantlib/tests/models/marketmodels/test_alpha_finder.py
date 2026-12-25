"""AlphaFinder for targets on every path of the algorithm, against C++."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.models.marketmodels.models.alpha_finder import AlphaFinder
from pquantlib.models.marketmodels.models.alpha_form_concrete import (
    AlphaFormInverseLinear,
    AlphaFormLinearHyperbolic,
)
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight

_CASES = load("java/models/marketmodels/alpha/finder")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_against_cpp(case: dict[str, Any]) -> None:
    p, expected = case["inputs"], case["expected"]
    times = [0.5, 1.0, 1.5, 2.0]
    form = AlphaFormLinearHyperbolic(times, 0.0) if p["hyperbolic"] else AlphaFormInverseLinear(times, 0.0)
    finder = AlphaFinder(form)
    solve = finder.solve_with_max_homogeneity if p["homogeneous"] else finder.solve
    vols = [-1.0] * 4
    found, alpha, a, b = solve(
        0.5, p["step"], [0.20, 0.21, 0.19], p["rateTwo"], [0.9, 0.85, 0.95], 1.0, 1.0, p["target"],
        1e-10, 10.0, -0.4, 100, vols,
    )
    assert found == expected["found"]
    for name, actual in (("alpha", alpha), ("a", a), ("b", b)):
        # C++ leaves what it does not compute as it was, -1 in the probe; here it is 0.
        tight(actual, 0.0 if expected[name] == -1.0 else expected[name], reason=name)
    for actual, value in zip(vols, expected["vols"], strict=True):
        tight(actual, value, reason="vols")
