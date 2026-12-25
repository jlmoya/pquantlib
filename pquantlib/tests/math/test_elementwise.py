"""The functions of the C++ standard library over an array.

What matters is which code runs: numpy brings its own ``exp`` for some processors, and it rounds differently there.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable

import numpy as np
import pytest

from pquantlib.math import elementwise
from pquantlib.math.array import Array

_X = np.linspace(-3.0, 40.0, 1001)


def _power(x: Array) -> Array:
    return elementwise.power(x, 0.7)


def _power_of_one(v: float) -> float:
    return math.pow(v, 0.7)


@pytest.mark.parametrize(
    ("over_array", "of_one", "x"),
    [
        (elementwise.exp, math.exp, _X),
        (elementwise.log, math.log, _X + 3.5),
        (elementwise.sin, math.sin, _X),
        (elementwise.cos, math.cos, _X),
        (_power, _power_of_one, _X + 3.5),
    ],
    ids=["exp", "log", "sin", "cos", "power"],
)
def test_each_element_comes_from_the_system_library(
    over_array: Callable[[Array], Array], of_one: Callable[[float], float], x: Array
) -> None:
    assert over_array(x).tolist() == [of_one(v) for v in x.tolist()]


def test_the_shape_is_kept() -> None:
    assert elementwise.exp(np.zeros((2, 3))).tolist() == [[1.0] * 3] * 2


def test_results_that_are_not_finite_are_those_of_cpp() -> None:
    """Where ``math`` raises an exception."""
    inf, nan = math.inf, math.nan
    for got, expected in (
        (elementwise.exp(np.array([0.0, 1000.0, -1000.0])), [1.0, inf, 0.0]),
        (elementwise.log(np.array([1.0, 0.0, -1.0])), [0.0, -inf, nan]),
        (elementwise.power(np.array([4.0, 0.0, -2.0]), -0.5), [0.5, inf, nan]),
    ):
        assert [struct.pack("d", abs(v)) for v in got] == [struct.pack("d", abs(v)) for v in expected]
        assert [v < 0.0 for v in got] == [v < 0.0 for v in expected]
