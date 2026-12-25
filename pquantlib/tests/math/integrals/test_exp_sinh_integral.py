"""Tests for ExpSinhIntegral against C++, which uses ``boost::math::quadrature::exp_sinh``.

Reference: migration-harness/references/java/math/integrals/exp/sinh/integral.json

The error estimate and the number of evaluations show that both sides use the same nodes and stop at the same level.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.integrals.exp_sinh_integral import ExpSinhIntegral
from pquantlib.testing import reference_reader, tolerance

_FUNCTIONS: Final[dict[str, Callable[[float], float]]] = {
    "x_exp": lambda x: x * math.exp(-x),
    "rational": lambda x: 1.0 / ((1.0 + x) * (1.0 + x)),
    "singular": lambda x: math.exp(-x) / math.sqrt(x),
    "oscillating": lambda x: math.cos(3.0 * x) * math.exp(-x),
    "peak": lambda x: math.exp(-(x - 5.0) * (x - 5.0)),
    "step": lambda x: 1.0 if x < 1.1 else 0.0,
    "zero": lambda _x: 0.0,
    "gauss": lambda x: math.exp(-x * x),
}


@pytest.mark.parametrize(
    "case",
    reference_reader.load("java/math/integrals/exp/sinh/integral")["cases"],
    ids=lambda c: c["name"],
)
def test_value_error_and_evaluations_match_cpp(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    integral = ExpSinhIntegral(inputs["tolerance"], inputs["refinements"])
    value = integral(_FUNCTIONS[inputs["function"]], inputs["a"], inputs["b"])
    assert integral.number_of_evaluations() == expected["evaluations"]
    tolerance.tight(value, expected["value"])
    tolerance.tight(integral.absolute_error(), expected["error"])


@pytest.mark.parametrize(
    ("a", "b"), [(0.0, 1.0), (-math.inf, math.inf), (-QL_MAX_REAL, QL_MAX_REAL), (math.nan, math.inf)]
)
def test_only_one_limit_may_be_infinite(a: float, b: float) -> None:
    with pytest.raises(LibraryException):
        ExpSinhIntegral()(_FUNCTIONS["gauss"], a, b)


def test_a_tolerance_above_one_is_refused_without_limits() -> None:
    """Boost suspects a confusion with a limit of the integral there, but not if limits are given."""
    integral = ExpSinhIntegral(1.5)
    with pytest.raises(LibraryException, match="unusually large"):
        integral.integrate(_FUNCTIONS["x_exp"])
    assert integral(_FUNCTIONS["x_exp"], 0.0, math.inf) > 0.0
