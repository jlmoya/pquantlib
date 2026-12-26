"""``set_interpolation`` of the Black variance curve and surface, compared with C++.

Reference: migration-harness/references/java/termstructures/volatility/equityfx/black/variance/interpolation.json
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.interpolations.bicubic_spline import Bicubic
from pquantlib.math.interpolations.cubic_interpolation import Cubic, DerivativeApprox
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import BlackVarianceSurface
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.cpp_suite.utilities import Flag

_TODAY = Date.from_ymd(15, Month.January, 2026)
_CASES: dict[str, dict[str, Any]] = {
    case["name"]: case
    for case in reference_reader.load("java/termstructures/volatility/equityfx/black/variance/interpolation")["cases"]
}


def test_curve_matches_cpp() -> None:
    inputs, expected = _CASES["curve"]["inputs"], _CASES["curve"]["expected"]
    curve = BlackVarianceCurve(
        reference_date=_TODAY,
        dates=[_TODAY + d for d in inputs["days"]],
        black_vol_curve=inputs["vols"],
        day_counter=Actual365Fixed(),
    )
    flag = Flag()
    curve.register_with(flag)
    curve.set_interpolation(Cubic(DerivativeApprox.Spline))
    assert flag.is_up()
    for t, cpp in zip(inputs["times"], expected, strict=True):
        tolerance.tight(curve.black_variance_at_time(t, 100.0, extrapolate=True), cpp)


@pytest.mark.parametrize("name", [name for name in _CASES if name != "curve"])
def test_surface_matches_cpp(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    surface = BlackVarianceSurface(
        reference_date=_TODAY,
        calendar=NullCalendar(),
        dates=[_TODAY + d for d in inputs["days"]],
        strikes=inputs["strikes"],
        black_vol_matrix=np.array(inputs["vols"]),
        day_counter=Actual365Fixed(),
    )
    flag = Flag()
    surface.register_with(flag)
    surface.set_interpolation(Bicubic())
    assert flag.is_up()
    for t, cpp in zip(inputs["times"], expected, strict=True):
        tolerance.tight(surface.black_variance_at_time(t, inputs["strike"], extrapolate=True), cpp)
