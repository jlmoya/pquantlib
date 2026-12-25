"""The SABR formulas near the forward and outside the domain of the parameters, against C++.

Reference: migration-harness/references/v143/ts/sabrformula.json
Probe:     migration-harness/cpp/probes/v143_ts_sabrformula/probe.cpp
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.math.interpolations.sabr_formula import (
    sabr_floch_kennedy_volatility,
    unsafe_sabr_volatility,
    unsafe_shifted_sabr_volatility,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.testing import reference_reader, tolerance

_REFERENCE: dict[str, list[dict[str, Any]]] = reference_reader.load("v143/ts/sabrformula")
_TYPES = {"lognormal": VolatilityType.ShiftedLognormal, "normal": VolatilityType.Normal}


def _arguments(case: dict[str, Any]) -> tuple[float, float, float, float, float, float, float]:
    strike, forward, expiry, alpha, beta, nu, rho = (
        float(case[k]) for k in ("strike", "forward", "expiry", "alpha", "beta", "nu", "rho")
    )
    return strike, forward, expiry, alpha, beta, nu, rho


def _same(actual: float, expected: float | str, what: str) -> None:
    e = float(expected)
    if math.isfinite(e):
        tolerance.tight(actual, e, reason=what)
    else:
        assert str(actual) == str(e), what


@pytest.mark.parametrize("key", ["near_the_forward", "outside_the_domain"])
def test_unsafe_formulas_match_cpp(key: str) -> None:
    for case in _REFERENCE[key]:
        for name, volatility_type in _TYPES.items():
            _same(unsafe_sabr_volatility(*_arguments(case), volatility_type), case[name], f"{name} {case}")
            _same(
                unsafe_shifted_sabr_volatility(*_arguments(case), 0.01, volatility_type),
                case[f"{name}_shifted"],
                f"{name} shifted {case}",
            )


def test_floch_kennedy_formula_matches_cpp() -> None:
    for case in _REFERENCE["floch_kennedy"]:
        _same(sabr_floch_kennedy_volatility(*_arguments(case)), case["volatility"], str(case))
