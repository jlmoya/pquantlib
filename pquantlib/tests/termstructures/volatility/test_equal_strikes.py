"""Interpolated smile sections with equal strikes, which C++ takes, and with unsorted ones, which it does not.

Reference: ``migration-harness/cpp/probes/java/termstructures/volatility/equal_strikes_probe.cpp``.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.cubic_interpolation import CubicNaturalSpline
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load

_INTERPOLATIONS = {"Linear": LinearInterpolation, "Cubic": CubicNaturalSpline}


@pytest.mark.parametrize(
    "case", load("java/termstructures/volatility/equal/strikes")["cases"], ids=lambda c: c["name"]
)
def test_matches_cpp(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]

    def smile() -> InterpolatedSmileSection:
        return InterpolatedSmileSection(
            strikes=inputs["strikes"],
            std_devs=inputs["deviations"],
            atm_level=0.025,
            exercise_time=2.0,
            day_counter=Actual365Fixed(),
            interpolator=_INTERPOLATIONS[inputs["kind"]],
            flat_strike_extrapolation=inputs["flat"],
        )

    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            smile().volatility(0.02)
        assert str(refused.value) == expected
        return
    section = smile()
    for strike, *cpp in expected:
        for actual, e in zip((section.volatility(strike), section.variance(strike)), cpp, strict=True):
            if e is None:
                assert not math.isfinite(actual)
            else:
                tolerance.tight(actual, e)
