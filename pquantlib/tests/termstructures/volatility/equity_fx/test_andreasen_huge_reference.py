"""AndreasenHugeVolatilityInterpl with every kind of interpolation and calibration against C++.

Reference: migration-harness/references/java/termstructures/volatility/andreasen/huge.json

C++'s own prices move by up to 7e-8 when the spot changes in its last bit. The port agrees to 1e-12 because it takes the
same steps to the optimum.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.andreasen_huge_volatility_interpl import (
    AndreasenHugeVolatilityInterpl,
    CalibrationType,
    InterpolationType,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_TODAY = Date.from_ymd(4, Month.January, 2018)
_CASES = {
    c["name"]: c
    for c in reference_reader.load("java/termstructures/volatility/andreasen/huge")["cases"]
}


def _entry(kind: OptionType, strike: float, months: int, vol: float) -> tuple[VanillaOption, SimpleQuote]:
    expiry = _TODAY + Period(months, TimeUnit.Months)
    return VanillaOption(PlainVanillaPayoff(kind, strike), EuropeanExercise(expiry)), SimpleQuote(vol)


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual365Fixed())


@pytest.mark.parametrize("name", [n for n in _CASES if n != "wings"])
def test_prices_and_local_volatilities_match_cpp(name: str) -> None:
    inputs: dict[str, Any] = _CASES[name]["inputs"]
    expected: dict[str, Any] = _CASES[name]["expected"]
    interpolation = AndreasenHugeVolatilityInterpl(
        [_entry(OptionType.Call, *entry) for entry in inputs["entries"]],
        SimpleQuote(100.0),
        _flat(inputs["r"]),
        _flat(inputs["q"]),
        InterpolationType[inputs["interpolation"]],
        CalibrationType[inputs["calibration"]],
        101,
    )
    nodes = [(t, k) for t in inputs["times"] for k in inputs["strikes"]]
    for (t, k), call, put, vol in zip(
        nodes, expected["call"], expected["put"], expected["localVol"], strict=True
    ):
        where = f"t={t}, strike={k}"
        tolerance.tight(interpolation.option_price(t, k, OptionType.Call), call, reason=where)
        tolerance.tight(interpolation.option_price(t, k, OptionType.Put), put, reason=where)
        tolerance.tight(interpolation.local_vol(t, k), vol, reason=where)
    _, largest, average = interpolation.calibration_error()
    tolerance.tight(largest, expected["maxError"])
    tolerance.tight(average, expected["avgError"])


def test_local_volatility_far_from_the_forward() -> None:
    """Where its square is negative, C++ sets the local volatility to 0.25."""
    interpolation = AndreasenHugeVolatilityInterpl(
        [_entry(OptionType.Put, strike, 12, 0.18) for strike in (50.0, 80.0, 100.0, 120.0, 150.0)],
        SimpleQuote(100.0),
        _flat(0.02),
        _flat(0.0),
        InterpolationType.CubicSpline,
        CalibrationType.Put,
        500,
    )
    minimum = QL_MAX_REAL
    strike = interpolation.min_strike()
    while strike < interpolation.max_strike():
        minimum = min(minimum, interpolation.local_vol(1.0, strike))
        strike *= 1.01
    tolerance.tight(minimum, _CASES["wings"]["expected"]["minimum"])
