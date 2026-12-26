"""Digital prices and densities of smile sections against C++ v1.44.1, from rates to index levels and beyond.

Both are difference quotients. C++ widens their gap with the strike, since a fixed one is lost in the digits of a large
strike. The first three tests are those of ``interpolatedsmilesection.cpp``. Reference:
``migration-harness/cpp/probes/java/termstructures/volatility/smile_section_gaps_probe.cpp``.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import pytest

from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/termstructures/volatility/smile/section/gaps")["cases"]
}
_VOLATILITY = 0.20


def _interpolated(level: float, volatility: float = _VOLATILITY) -> InterpolatedSmileSection:
    return InterpolatedSmileSection(
        strikes=[0.9 * level, level, 1.1 * level],
        std_devs=[volatility] * 3,
        atm_level=level,
        exercise_time=1.0,
        interpolator=LinearInterpolation,
    )


@pytest.mark.parametrize("level", [1.0e2, 1.0e3, 1.0e6, 1.0e11])
def test_digital_option_price_at_large_strikes(level: float) -> None:
    expected = CumulativeNormalDistribution()(-0.5 * _VOLATILITY)
    assert __import__('tolspy3').under((_interpolated(level).digital_option_price(level, 1, 1.0)), (expected), (1.0e-4), False, 'pquantlib/tests/termstructures/volatility/test_smile_section_gaps.py:47')


@pytest.mark.parametrize("level", [1.0e2, 2.5e3, 5.0e3, 3.8e4, 1.0e6, 1.0e11])
def test_density_at_large_strikes(level: float) -> None:
    expected = NormalDistribution()(-0.5 * _VOLATILITY) / (level * _VOLATILITY)
    calculated = _interpolated(level).density(level, 1.0)
    assert math.isfinite(calculated)
    assert abs(calculated - expected) / expected <= 1.0e-3


def test_density_honours_explicit_gap() -> None:
    level, gap = 1.0e11, 1.0e10

    def call(strike: float) -> float:
        return black_formula(OptionType.Call, strike, level, _VOLATILITY)

    expected = (call(level - gap) - 2.0 * call(level) + call(level + gap)) / (gap * gap)
    assert abs(_interpolated(level).density(level, 1.0, gap) - expected) / expected <= 1.0e-8


def _section(given: dict[str, Any]) -> SmileSection:
    if given["kind"] == "interpolated":
        return _interpolated(given["forward"], given["volatility"])
    return FlatSmileSection(
        volatility=given["volatility"],
        exercise_time=1.0,
        atm_level=given["forward"],
        volatility_type=VolatilityType.Normal if given["kind"] == "normal" else VolatilityType.ShiftedLognormal,
        shift=given["shift"],
    )


@pytest.mark.parametrize("name", _CASES)
def test_matches_cpp(name: str) -> None:
    given, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    section, strike = _section(given), given["strike"]
    gap = {"gap": given["gap"]} if "gap" in given else {}
    # what one digit of the option price is after its division by the gap
    digit = sys.float_info.epsilon * max(abs(given["forward"]), abs(strike))
    digital_gap = max(given.get("gap", 1.0e-5), 1.0e-10 * abs(strike))
    density_gap = max(given.get("gap", 1.0e-4), 1.0e-6 * abs(strike))
    actual = {
        "call": (section.digital_option_price(strike, 1, 0.9, **gap), digit / digital_gap),
        "put": (section.digital_option_price(strike, -1, 0.9, **gap), digit / digital_gap),
        "density": (section.density(strike, 0.9, **gap), 2.0 * digit / density_gap**2),
    }
    assert actual.keys() == expected.keys()
    for key, (value, floor) in actual.items():
        tolerance.custom(
            value,
            expected[key]["value"],
            abs_tol=max(1.0e-14, floor, expected[key]["change"]),
            rel_tol=1.0e-12,
            reason=f"{name} {key}: rounding of the option prices over the gap, or how far C++ moves in the last digit",
        )
