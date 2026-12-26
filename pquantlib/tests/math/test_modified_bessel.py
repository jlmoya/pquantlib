"""Modified Bessel functions against C++.

Probe source: migration-harness/cpp/probes/v143_math_modifiedbessel/probe.cpp
Reference:    migration-harness/references/v143/math/modifiedbessel.json
Probe source: migration-harness/cpp/probes/java/math/modified_bessel_probe.cpp
Reference:    migration-harness/references/java/math/modified/bessel.json
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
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


_ORDERS: list[dict[str, Any]] = reference_reader.load("java/math/modified/bessel")["cases"]
_NATIVE_ORDERS = [r["cases"] for r in reference_reader.load_every_system("java/math/modified/bessel")]
_I_MOVED: dict[str, list[float]] = {
    case["name"]: [max(moved) for moved in zip(*(c["expected"]["moved"] for c in same_case), strict=True)]
    for same_case in zip(*_NATIVE_ORDERS, strict=True)
    for case in same_case[:1]
}

# At 1+i the subtraction before division by sin(pi*nu) magnifies rounding
# (modifiedbessel.cpp:199-201). Require one complete native pair, without mixing components.
_CANCELLED = (1.000000002, 1 + 1j)
_K_PAIRS = {
    (complex(*row[2]), complex(*row[4]))
    for cases in _NATIVE_ORDERS
    for case in cases
    for row in case["expected"]["complex"]
    if (case["inputs"]["nu"], complex(*row[0])) == _CANCELLED
}

# Relative changes in each v1.44.1 result for a one-ULP step in either
# component, rounded down. At -20+i the native Linux/macOS spread is larger
# (8.143037e-9 for each of these three results), so use that measurement.
_OTHER_MOVED = {
    ("i_weighted", 12, 12 + 5.1j): 2.58605e-12,
    ("i_weighted", 30, 12 + 5.1j): 6.145e-11,
    ("i_weighted", 30, 15 - 3j): 4.26e-10,
    ("i_weighted", 30, -20 + 1j): 8.143037e-9,
    ("i_weighted", 30, 25j): 2.348824e-9,
    ("k", 30, -20 + 1j): 8.143037e-9,
    ("k", 30, 25j): 4.762559e-11,
    ("k_weighted", 30, -20 + 1j): 8.143037e-9,
    ("k_weighted", 30, 25j): 4.762675e-11,
}


def _check_orders(
    case: dict[str, Any],
    rows: list[list[Any]],
    argument: Callable[[Any], complex],
    i_moved: list[float] | None = None,
) -> None:
    """The probe perturbs only unweighted I, so its measured movement applies only to that column."""
    nu = case["inputs"]["nu"]
    for (text, *expected), movement in zip(rows, i_moved or [0.0] * len(rows), strict=True):
        x = argument(text)
        k_pair: list[complex] = []
        for name, value in zip(("i", "k", "i_weighted", "k_weighted"), expected, strict=True):
            function, where = _FUNCTIONS[name], f"{name} of order {nu} at {x}"
            if isinstance(value, str) and value.startswith("error: "):
                with pytest.raises(LibraryException) as caught:
                    function(nu, x)
                assert str(caught.value) == value.removeprefix("error: "), where
            else:
                e = argument(value)
                actual = function(nu, x)
                if (nu, x) == _CANCELLED and name in ("k", "k_weighted"):
                    k_pair.append(actual)
                elif cmath.isfinite(e):
                    change = movement if name == "i" else _OTHER_MOVED.get((name, nu, x), 0.0)
                    limit = max(1.0e-12, change)
                    assert abs(actual - e) <= limit * abs(e), f"{where}: {actual}, C++ {e}"
                else:
                    assert str(actual) == str(e), where
        if (nu, x) == _CANCELLED:
            assert tuple(k_pair) in _K_PAIRS


@pytest.mark.parametrize("case", _ORDERS, ids=lambda c: c["name"])
def test_orders_at_and_next_to_integers(case: dict[str, Any]) -> None:
    _check_orders(case, case["expected"]["real"], float)
    _check_orders(
        case, case["expected"]["complex"], lambda z: complex(float(z[0]), float(z[1])), _I_MOVED[case["name"]]
    )


@pytest.mark.parametrize(
    ("nu", "x", "expected_i", "expected_k"),
    [
        (0.0, 2.0, 2.279585302336067, 0.1138938727495334),
        (1.0, 2.0, 1.590636854637329, 0.1398658818165224),
        (2.0, 2.0, 0.6889484476987382, 0.2537597545660559),
        (5.0, 2.0, 0.009825679323131702, 9.431049100596468),
        (0.5, 13.0, 48951.57328321644, 7.857058697340969e-07),
        (0.5, 14.0, 128223.8446632749, 2.785307663176792e-07),
        (2.3, 20.0, 38035457.61215977, 6.531642087006757e-10),
        (1.2, 30.0, 762821352844.8658, 2.183426121339329e-14),
    ],
)
def test_modified_bessel_functions_regression_cases(
    nu: float, x: float, expected_i: float, expected_k: float
) -> None:
    """# C++ parity: test-suite/functions.cpp, testModifiedBesselFunctionsRegressionCases."""
    tolerance_ = 5e4 * 2.220446049250313e-16
    assert abs(modified_bessel_i(nu, x) - expected_i) <= tolerance_ * expected_i
    assert abs(modified_bessel_k(nu, x) - expected_k) <= tolerance_ * expected_k


def test_weighted_modified_bessel_functions() -> None:
    """# C++ parity: test-suite/functions.cpp, testWeightedModifiedBesselFunctions."""
    epsilon = 2.220446049250313e-16
    pairs = (
        (modified_bessel_i_exponentially_weighted, modified_bessel_i),
        (modified_bessel_k_exponentially_weighted, modified_bessel_k),
    )
    for i in range(21):
        nu = -5.0 + 0.5 * i
        x = 0.1
        while x <= 15.0:
            for weighted, plain in pairs:
                expected = plain(nu, x) * math.exp(-x)
                limit = max(epsilon, 1e3 * epsilon * abs(expected) * max(math.exp(x), 1.0))
                assert abs(expected - weighted(nu, x)) <= limit, (nu, x)
            x += 0.5
        x = -5.0
        while x <= 5.0:
            y = -5.0
            while y <= 5.0:
                z = complex(x, y)
                for weighted, plain in pairs:
                    calculated = weighted(nu, z)
                    expected_z = plain(nu, z) * cmath.exp(-z)
                    limit = max(epsilon, 1e3 * epsilon * abs(calculated))
                    # both are NaN at zero for negative integer orders
                    assert not abs(calculated - expected_z) > limit, (nu, z)
                y += 0.5
            x += 0.5
