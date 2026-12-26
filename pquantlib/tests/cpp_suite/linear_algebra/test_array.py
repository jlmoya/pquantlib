"""Arrays, which are arrays of NumPy here.

# C++ parity: test-suite/array.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from pquantlib.math import elementwise
from pquantlib.math.array import Array, resize
from pquantlib.math.constants import QL_EPSILON

from ._tools import Failures


def _array(*values: float) -> Array:
    return np.array(values, dtype=np.float64)


def test_construction() -> None:
    a1 = _array()
    assert a1.size == 0

    size = 5
    assert np.empty(size).size == size

    value = 42.0
    a3: Array = np.full(size, value)
    assert a3.size == size
    assert all(a3[i] == value for i in range(size))

    increment = 3.0
    a4 = value + increment * np.arange(size)
    assert a4.dtype == np.float64
    assert a4.size == size
    assert all(a4[i] == value + i * increment for i in range(size))

    assert a1.copy().size == a1.size
    a6 = a3.copy()
    assert a6 is not a3
    assert a6.size == a3.size
    assert all(a6[i] == a3[i] for i in range(size))

    a10 = np.arange(5, dtype=np.float64)
    a10[:] = a10 * a10
    assert all(abs(a10[i] - float(i) * float(i)) < 1e-5 for i in range(a10.size))

    a11 = _array(1, 2, 3, 4, 5)
    assert a11.dtype == np.float64
    assert a11.size == size
    assert all(a11[i] == float(i + 1) for i in range(size))


def test_array_functions() -> None:
    a = _array(*(math.sin(float(i)) + 1.1 for i in range(5)))
    exponential = -2.3
    functions: tuple[tuple[str, Array, Callable[[float], float]], ...] = (
        ("Pow", elementwise.power(a, exponential), lambda x: math.pow(x, exponential)),
        ("Exp", elementwise.exp(a), math.exp),
        ("Log", elementwise.log(a), math.log),
        ("Sqrt", np.sqrt(a), math.sqrt),
        ("Abs", np.abs(a), abs),
    )

    failures = Failures()
    for name, calculated, function in functions:
        for i, x in enumerate(a.tolist()):
            failures.within(float(calculated[i]), function(x), 10 * QL_EPSILON, name, i)
    failures.check()


def test_array_resize() -> None:
    failures = Failures()

    def check(a: Array, size: int, kept: int) -> None:
        assert a.size == size
        for i in range(kept):
            failures.close(float(a[i]), float(1 + i), 10 * QL_EPSILON, "size", size, "element", i)

    a: Array = 1.0 + 1.0 * np.arange(10, dtype=np.float64)
    check(a, 10, 10)
    a = resize(a, 5)
    check(a, 5, 5)
    prefix = a
    a = resize(a, 15)
    check(a, 15, 5)
    assert not np.shares_memory(a, prefix)
    assert np.all(a[5:] == 0.0)

    address = a.ctypes.data
    a = resize(a, a.size)
    assert a.ctypes.data == address
    a = resize(a, 10)
    check(a, 10, 5)
    assert a.ctypes.data == address
    assert resize(a, 0).size == 0
    with pytest.raises(ValueError, match="negative dimensions"):
        resize(a, -1)
    failures.check()


def test_array_operators() -> None:
    a = _array(1.1, 2.2, 3.3)
    zeros = _array(0.0, 0.0, 0.0)

    failures = Failures()
    for name, calculated, expected in (
        ("+a", +a, _array(1.1, 2.2, 3.3)),
        ("-a", -a, _array(-1.1, -2.2, -3.3)),
        ("a + a", a + a, _array(2.2, 4.4, 6.6)),
        ("a + x", a + 1.1, _array(2.2, 3.3, 4.4)),
        ("x + a", 1.1 + a, _array(2.2, 3.3, 4.4)),
        ("a - a", a - a, zeros),
        ("a - x", a - 1.1, _array(0.0, +1.1, +2.2)),
        ("x - a", 1.1 - a, _array(0.0, -1.1, -2.2)),
        ("a * a", a * a, _array(1.1 * 1.1, 2.2 * 2.2, 3.3 * 3.3)),
        ("a * x", a * 1.1, _array(1.1 * 1.1, 2.2 * 1.1, 3.3 * 1.1)),
        ("x * a", 1.1 * a, _array(1.1 * 1.1, 2.2 * 1.1, 3.3 * 1.1)),
        ("a / a", a / a, _array(1.0, 1.0, 1.0)),
        ("a / x", a / 1.1, _array(1.1 / 1.1, 2.2 / 1.1, 3.3 / 1.1)),
        ("x / a", 1.1 / a, _array(1.1 / 1.1, 1.1 / 2.2, 1.1 / 3.3)),
    ):
        failures.close_arrays(calculated, expected, 100 * QL_EPSILON, name)
    failures.check()
