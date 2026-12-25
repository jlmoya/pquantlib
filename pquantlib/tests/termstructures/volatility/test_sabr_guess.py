"""The first guess of SABR parameters, and the cubic equation solver behind it, against C++.

Reference: migration-harness/references/java/termstructures/volatility/sabr/guess.json
Probe:     migration-harness/cpp/probes/java/termstructures/volatility/sabr_guess_probe.cpp
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.cubic_roots import cubic_roots
from pquantlib.math.interpolations.sabr_formula import sabr_guess
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.testing import reference_reader, tolerance

_CASES: list[dict[str, Any]] = reference_reader.load("java/termstructures/volatility/sabr/guess")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_guess_matches_cpp(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    if case["name"].startswith("cubic/"):
        computed = list(cubic_roots(*inputs["coefficients"]))
    else:
        computed = list(
            sabr_guess(
                inputs["k_m"],
                inputs["vol_m"],
                inputs["k_0"],
                inputs["vol_0"],
                inputs["k_p"],
                inputs["vol_p"],
                inputs["forward"],
                inputs["expiry"],
                inputs["beta"],
                inputs["shift"],
                VolatilityType[inputs["type"]],
            )
        )
        expected = [expected[key] for key in ("alpha", "beta", "nu", "rho")]
    for i, (a, e) in enumerate(zip(computed, expected, strict=True)):
        if e == "NaN":
            assert math.isnan(a), f"[{i}] {a}"
        else:
            tolerance.tight(a, e, reason=f"[{i}]")


def test_unknown_volatility_type_raises() -> None:
    with pytest.raises(LibraryException, match="unknown volatility type"):
        sabr_guess(0.9, 0.2, 1.0, 0.2, 1.1, 0.2, 1.0, 1.0, 0.5, 0.0, 7)  # pyright: ignore[reportArgumentType]
