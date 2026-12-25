"""Modified Bessel functions against C++.

Probe source: migration-harness/cpp/probes/v143_math_modifiedbessel/probe.cpp
Reference:    migration-harness/references/v143/math/modifiedbessel.json
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.modified_bessel import (
    modified_bessel_i,
    modified_bessel_i_exponentially_weighted,
    modified_bessel_k,
    modified_bessel_k_exponentially_weighted,
)
from pquantlib.testing import reference_reader, tolerance

_REF: dict[str, Any] = reference_reader.load("v143/math/modifiedbessel")

_FUNCTIONS = {
    "i": modified_bessel_i,
    "i_weighted": modified_bessel_i_exponentially_weighted,
    "k": modified_bessel_k,
    "k_weighted": modified_bessel_k_exponentially_weighted,
}


@pytest.mark.parametrize("case", _REF["real"], ids=lambda c: f"{c['nu']}, {c['x']}")
def test_real_argument(case: dict[str, float]) -> None:
    for name, function in _FUNCTIONS.items():
        if name in case:
            actual = function(case["nu"], float(case["x"]))
            assert isinstance(actual, float)
            # tight() accepts 1e-14 absolute, which hides the small values here
            expected = case[name] or 1.0
            tolerance.tight(actual / expected, case[name] / expected, reason=name)


@pytest.mark.parametrize("case", _REF["complex"], ids=lambda c: f"{c['nu']}, {c['z']}")
def test_complex_argument(case: dict[str, Any]) -> None:
    for name, function in _FUNCTIONS.items():
        if name in case:
            actual = function(case["nu"], complex(*case["z"]))
            expected = complex(*case[name])
            tolerance.tight(abs(actual - expected) / abs(expected), 0.0, reason=name)


def test_negative_order_at_zero() -> None:
    ref = _REF["at_zero"]
    assert modified_bessel_i(ref["nu"], 0.0) == float(ref["i"])
    assert modified_bessel_i_exponentially_weighted(ref["nu"], 0.0) == float(ref["i_weighted"])
    assert modified_bessel_k(-ref["nu"], 0.0) == float(ref["k"])


def test_negative_real_argument_is_refused() -> None:
    for function in (modified_bessel_i, modified_bessel_i_exponentially_weighted):
        with pytest.raises(LibraryException) as caught:
            function(0.5, -1.0)
        assert str(caught.value) == _REF["negative_error"]


@pytest.mark.parametrize(
    ("nu", "x", "expected_i", "expected_k"),
    [
        (-1.3, 2.0, 1.2079888436539505, 0.1608243636110430),
        (1.3, 2.0, 1.2908192151358788, 0.1608243636110430),
        (0.001, 2.0, 2.2794705965773794, 0.1138938963603362),
        (1.2, 0.5, 0.1768918783499572, 2.1086579232338192),
        (2.3, 0.1, 0.00037954958988425198, 572.096866928290183),
        (-2.3, 1.1, 1.07222017902746969, 1.88152553684107371),
        (-10.0001, 1.1, 13857.7715614282552, 69288858.9474423379),
    ],
)
def test_exact_values(nu: float, x: float, expected_i: float, expected_k: float) -> None:
    """The table of testModifiedBesselFunctions with its tolerance (functions.cpp)."""
    tolerance_ = 5e4 * 2.220446049250313e-16
    assert abs(modified_bessel_i(nu, x) - expected_i) <= tolerance_ * abs(expected_i)
    assert abs(modified_bessel_k(nu, x) - expected_k) <= tolerance_ * max(expected_i, expected_k)


_FAR: dict[str, Any] = reference_reader.load("v143/math/besseloverflow")


def _check_far(actual: float, expected: float | str | None, name: str) -> None:
    if expected is None:
        assert math.isnan(actual), name
    elif isinstance(expected, str):
        assert actual == float(expected), name
    elif expected == 0.0:
        assert actual == 0.0, name
    else:
        tolerance.tight(actual / expected, 1.0, reason=name)


@pytest.mark.parametrize("case", _FAR["real"], ids=lambda c: f"{c['nu']}, {c['x']}")
def test_real_argument_whose_exponential_overflows(case: dict[str, Any]) -> None:
    for name, function in _FUNCTIONS.items():
        _check_far(function(case["nu"], float(case["x"])), case[name], name)


@pytest.mark.parametrize("case", _FAR["complex"], ids=lambda c: f"{c['nu']}, {c['x']}")
def test_complex_argument_whose_exponential_overflows(case: dict[str, Any]) -> None:
    for name, function in _FUNCTIONS.items():
        actual = function(case["nu"], complex(*case["x"]))
        _check_far(actual.real, case[name][0], name)
        _check_far(actual.imag, case[name][1], name)
