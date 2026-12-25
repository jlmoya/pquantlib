"""The five interpolated yield curves before, at and beyond their last node, where C++ keeps the last forward rate.

Reference: ``migration-harness/cpp/probes/java/termstructures/yield/interpolated_curves_beyond_the_end_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.interpolations.backward_flat import BackwardFlat
from pquantlib.math.interpolations.cubic_interpolation import Cubic
from pquantlib.math.interpolations.linear import Linear
from pquantlib.math.interpolations.log_interpolation import LogLinear, MonotonicLogCubic
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.termstructures.yield_.interpolated_forward_curve import InterpolatedForwardCurve
from pquantlib.termstructures.yield_.interpolated_simple_zero_curve import InterpolatedSimpleZeroCurve
from pquantlib.termstructures.yield_.interpolated_spread_discount_curve import InterpolatedSpreadDiscountCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, list[dict[str, Any]]] = {
    c["name"]: c["expected"] for c in load("java/termstructures/yield/interpolated/curves/beyond/the/end")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DATES = [_TODAY + days for days in (0, 180, 400, 800, 1800, 3650)]
_DISCOUNTS = [1.0, 0.99, 0.975, 0.94, 0.85, 0.66]
_RATES = [0.02, 0.021, 0.024, 0.029, 0.034, 0.042]
_DAY_COUNTER = Actual365Fixed()
_INTERPOLATORS: dict[str, Any] = {
    "linear": Linear(),
    "cubic": Cubic(),
    "loglinear": LogLinear(),
    "logcubic": MonotonicLogCubic(),
    "flat": BackwardFlat(),
}


def _curve(name: str) -> YieldTermStructure:
    kind, _, interpolation = name.partition("_")
    interpolator = _INTERPOLATORS[interpolation].interpolate
    match kind:
        case "discount":
            return InterpolatedDiscountCurve(_DATES, _DISCOUNTS, _DAY_COUNTER, interpolator=interpolator)
        case "zero":
            return InterpolatedZeroCurve(_DATES, _RATES, _DAY_COUNTER, interpolator=interpolator)
        case "forward":
            return InterpolatedForwardCurve(_DATES, _RATES, _DAY_COUNTER, interpolator=interpolator)
        case "simple":
            return InterpolatedSimpleZeroCurve(_DATES, _RATES, _DAY_COUNTER, interpolator=interpolator)
        case "spread":
            base = FlatForward.from_rate(_TODAY, 0.015, _DAY_COUNTER)
            base.enable_extrapolation()
            return InterpolatedSpreadDiscountCurve(base, _DATES, _DISCOUNTS, interpolator=interpolator)
        case _:
            raise ValueError(name)


@pytest.mark.parametrize("name", _CASES)
def test_curve_matches_cpp(name: str) -> None:
    curve = _curve(name)
    continuous = Compounding.Continuous
    for row in _CASES[name][:-1]:
        t = row["t"]
        actual = {
            "discount": curve.discount(t, True),
            "zero": curve.zero_rate(t, continuous, extrapolate=True).rate(),
            "instantaneous": curve.forward_rate(t, t, continuous, extrapolate=True).rate(),
            "forward": curve.forward_rate(t, t + 0.5, continuous, extrapolate=True).rate(),
        }
        for what, value in actual.items():
            tolerance.tight(value, row[what], reason=f"{what} at {t}")
    last = _DATES[-1]
    at_last = curve.forward_rate(last, last, continuous, extrapolate=True, result_day_counter=_DAY_COUNTER).rate()
    tolerance.tight(at_last, _CASES[name][-1]["atLastDate"], reason="at the last date")
