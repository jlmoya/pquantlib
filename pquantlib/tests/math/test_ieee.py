"""``pquantlib.math.ieee`` against numpy, whose numbers follow IEEE 754 as C++ does."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from pquantlib.math import ieee

_X = (0.0, -0.0, 1.0, -1.0, 2.0, -2.5, 3.0, -3.0, 1e-300, 1e300, -1e300, 710.0, math.inf, -math.inf, math.nan)


@pytest.mark.parametrize(("ours", "theirs"), [(ieee.divide, np.divide), (ieee.power, np.power)])
def test_functions_of_two_numbers(
    ours: Callable[[float, float], float], theirs: Callable[[float, float], float]
) -> None:
    with np.errstate(all="ignore"):
        for a in _X:
            for b in _X:
                np.testing.assert_equal(ours(a, b), float(theirs(a, b)), err_msg=f"{a}, {b}")


@pytest.mark.parametrize(
    ("ours", "theirs"), [(ieee.exp, np.exp), (ieee.cosh, np.cosh), (ieee.log, np.log), (ieee.sqrt, np.sqrt), (ieee.asin, np.arcsin)]
)
def test_functions_of_one_number(ours: Callable[[float], float], theirs: Callable[[float], float]) -> None:
    with np.errstate(all="ignore"):
        for x in _X:
            np.testing.assert_allclose(ours(x), float(theirs(x)), rtol=1e-15, err_msg=str(x))
