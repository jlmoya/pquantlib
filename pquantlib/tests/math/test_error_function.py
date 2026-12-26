"""ErrorFunction against C++, digit by digit.

Probe source: migration-harness/cpp/probes/v143_math_errorfunction/probe.cpp
Reference:    migration-harness/references/v143/math/errorfunction.json
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.math.error_function import ErrorFunction
from pquantlib.testing import reference_reader, tolerance

_REF: dict[str, Any] = reference_reader.load("v143/math/errorfunction")


@pytest.mark.parametrize("case", _REF["values"], ids=lambda c: f"{c[0]}")
def test_every_digit(case: list[float]) -> None:
    point, plus, minus = case
    # The probe negates a Real. Negating the JSON integer 0 would lose the sign.
    x = float(point)
    tolerance.exact(ErrorFunction()(x), plus)
    tolerance.exact(ErrorFunction()(-x), minus)


def test_not_finite() -> None:
    assert [ErrorFunction()(math.inf), ErrorFunction()(-math.inf)] == _REF["at_infinity"]
    assert _REF["at_nan"] == "nan"
    assert math.isnan(ErrorFunction()(math.nan))
