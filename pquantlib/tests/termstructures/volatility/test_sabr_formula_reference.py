"""The SABR formulas near the forward and outside the domain of the parameters, against C++.

Reference: migration-harness/references/v143/ts/sabrformula.json
Probe:     migration-harness/cpp/probes/v143_ts_sabrformula/probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.sabr_formula import (
    sabr_floch_kennedy_volatility,
    shifted_sabr_smile,
    shifted_sabr_volatility,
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


def _one_strike(k: float, *rest: Any) -> list[float]:
    return [shifted_sabr_volatility(k, *rest)]


def _outcome(volatilities: Callable[[], list[float]]) -> list[str]:
    """Every digit of the volatilities, or the message of the error."""
    try:
        return [repr(v) for v in volatilities()]
    except LibraryException as error:
        return [str(error)]


@pytest.mark.parametrize("volatility_type", list(_TYPES.values()))
@pytest.mark.parametrize("key", ["near_the_forward", "outside_the_domain"])
def test_a_smile_has_the_volatilities_of_its_strikes(key: str, volatility_type: VolatilityType) -> None:
    """The calibrations ask for the smile: every digit and every error must be that of a single strike."""
    for case in _REFERENCE[key]:
        strike, forward, t, alpha, beta, nu, rho = _arguments(case)
        rest = (forward, t, alpha, beta, nu, rho, 0.01, volatility_type)
        strikes = [strike, forward, 0.5 * strike + 0.01]
        expected: list[str] = []
        for k in strikes:
            expected += _outcome(partial(_one_strike, k, *rest))
        if any("not allowed" in outcome for outcome in expected):
            expected = [next(outcome for outcome in expected if "not allowed" in outcome)]
        assert _outcome(partial(shifted_sabr_smile, strikes, *rest)) == expected, case
