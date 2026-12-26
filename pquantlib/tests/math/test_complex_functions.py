"""The complex functions against those of the C++ standard library."""

from __future__ import annotations

import cmath
import math
import sys
from typing import Any

import numpy as np
import pytest

from pquantlib.math import complex_functions
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import exact


@pytest.mark.skipif(sys.platform != "darwin", reason="the reference holds the last bits of macOS")
@pytest.mark.parametrize("case", load("v143/math/complexfunctions")["cases"])
def test_every_bit_is_that_of_cpp(case: dict[str, Any]) -> None:
    z, w, x = complex(*case["z"]), complex(*case["w"]), case["x"]
    calculated = {
        "z / w": complex_functions.divide(z, w),
        "x / w": complex_functions.divide(x, w),
        "log z": complex_functions.log(z),
        "sqrt z": complex_functions.sqrt(z),
        "z^w": complex_functions.power(z, w),
        "x^w": complex_functions.power(x, w),
        "z^x": complex_functions.power(z, x),
    }
    for name, value in calculated.items():
        exact(value.real, case[name][0])
        exact(value.imag, case[name][1])


def test_quotients_of_arrays_are_those_of_numbers() -> None:
    parts = np.random.default_rng(1).normal(size=(4, 10000)) * 2.0 ** np.arange(-20, 20).repeat(250)
    for a, b, c, d, re, im in np.vstack([parts, *complex_functions.divide_arrays(*parts)]).T.tolist():
        expected = complex_functions.divide(complex(a, b), complex(c, d))
        exact(re, expected.real)
        exact(im, expected.imag)


def test_the_ends_of_the_range() -> None:
    with pytest.raises(ZeroDivisionError):
        complex_functions.divide(1.0 + 1.0j, 0.0j)
    assert complex_functions.divide(1.0 + 2.0j, complex(math.inf, 0.0)) == 0.0
    assert complex_functions.divide(complex(2e300, 4e300), complex(2e300, 0.0)) == 1.0 + 2.0j
    assert complex_functions.divide(complex(4e-310, 0.0), complex(0.0, 4e-310)) == -1.0j
    assert complex_functions.power(0.0j, 2.0) == 0.0
    assert cmath.isinf(complex_functions.sqrt(complex(math.inf, 1.0)))
