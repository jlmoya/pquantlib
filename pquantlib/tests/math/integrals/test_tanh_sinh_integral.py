"""Tests for TanhSinhIntegral against C++, which uses ``boost::math::quadrature::tanh_sinh``.

Reference: migration-harness/references/java/math/integrals/tanh/sinh/integral.json
Probe:     migration-harness/cpp/probes/java/math/integrals/tanh_sinh_integral_probe.cpp

The error estimate and the number of evaluations show that both sides use the same nodes and stop at the same level.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math import ieee
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.integrals.tanh_sinh_integral import TanhSinhIntegral
from pquantlib.termstructures.volatility.abcd import AbcdFunction, AbcdSquared
from pquantlib.testing import reference_reader

_FUNCTIONS: Final[dict[str, Callable[[float], float]]] = {
    "x_exp": lambda x: x * math.exp(-abs(x)),
    "rational": lambda x: 1.0 / (1.0 + x * x),
    "oscillating": lambda x: ieee.cos(3.0 * x) * math.exp(-0.5 * x * x),
    "peak": lambda x: math.exp(-(x - 5.0) * (x - 5.0)),
    "step": lambda x: 1.0 if -1.0 < x < 1.1 else 0.0,
    "zero": lambda _x: 0.0,
    "inverse_root": lambda x: ieee.divide(1.0, ieee.sqrt(x)),
    "logarithm": ieee.log,
    "root_of_circle": lambda x: ieee.sqrt(1.0 - x * x),
    "inverse_root_of_circle": lambda x: ieee.divide(1.0, ieee.sqrt(1.0 - x * x)),
    "inverse": lambda x: ieee.divide(1.0, x),
    "undefined": lambda _x: math.nan,
    "undefined_in_the_middle": lambda x: math.nan if __import__('tolspy3').under((x), (0.3), (0.01), True, 'pquantlib/tests/math/integrals/test_tanh_sinh_integral.py:37') else 1.0,
    "undefined_on_the_left": lambda x: math.nan if x < 0.001 else x,
}


@pytest.mark.parametrize(
    "case",
    reference_reader.load("java/math/integrals/tanh/sinh/integral")["cases"],
    ids=lambda c: c["name"],
)
def test_value_error_and_evaluations_match_cpp(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    integral = TanhSinhIntegral(inputs["tolerance"], inputs["refinements"], inputs["min_complement"])
    f = _FUNCTIONS[inputs["function"]]
    if "message" in expected:
        with pytest.raises(LibraryException) as error:
            integral(f, inputs["a"], inputs["b"])
        # an assertion of Boost comes before its message where the library is built with assertions
        if not expected["message"].startswith("Boost assertion failed"):
            assert str(error.value) == expected["message"]
        return
    value, estimate = integral(f, inputs["a"], inputs["b"]), integral.absolute_error()
    assert integral.number_of_evaluations() == expected["evaluations"]
    assert __import__('tolspy3').under((value), (expected["value"]), (1.0e-12 * abs(expected["value"])), False, 'pquantlib/tests/math/integrals/test_tanh_sinh_integral.py:60') or __import__('tolspy3').under((value), (expected["value"]), (1.0e-14), True, 'pquantlib/tests/math/integrals/test_tanh_sinh_integral.py:60')
    # the estimate is a difference of two sums and has their rounding error, which grows with the absolute values of the terms
    size = abs(integral(lambda x: abs(f(x)), inputs["a"], inputs["b"]))
    assert __import__('tolspy3').under((estimate), (expected["error"]), (1.0e-12 * expected["error"] + 4.0e-16 * size), False, 'pquantlib/tests/math/integrals/test_tanh_sinh_integral.py:63')


def test_tanh_sinh() -> None:
    """``testTanhSinh``, test-suite/integrals.cpp:186-190."""
    integral = TanhSinhIntegral()
    cases: list[tuple[Callable[[float], float], float, float, float]] = [
        (lambda _x: 0.0, 0.0, 1.0, 0.0),
        (lambda _x: 1.0, 0.0, 1.0, 1.0),
        (lambda x: x, 0.0, 1.0, 0.5),
        (lambda x: x * x, 0.0, 1.0, 1.0 / 3.0),
        (math.sin, 0.0, math.pi, 2.0),
        (math.cos, 0.0, math.pi, 0.0),
        (NormalDistribution(), -10.0, 10.0, 1.0),
        (
            AbcdSquared(0.07, 0.07, 0.5, 0.1, 8.0, 10.0),
            5.0,
            6.0,
            AbcdFunction(0.07, 0.07, 0.5, 0.1).covariance(5.0, 6.0, 8.0, 10.0),
        ),
    ]
    for f, a, b, expected in cases:
        assert __import__('tolspy3').under((integral(f, a, b)), (expected), (1.0e-6), False, 'pquantlib/tests/math/integrals/test_tanh_sinh_integral.py:85')
