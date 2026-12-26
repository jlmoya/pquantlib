"""A variance surface with another interpolation against C++, to the last digit.

Reference: migration-harness/cpp/probes/java/termstructures/volatility/equityfx/variance_surface_interpolation_probe.cpp
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.interpolations.bicubic_spline import Bicubic
from pquantlib.math.interpolations.bilinear import Bilinear
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import BlackVarianceSurface
from pquantlib.testing import reference_reader
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASE: dict[str, Any] = reference_reader.load(
    "java/termstructures/volatility/equityfx/variance/surface/interpolation"
)["cases"][0]


class _Count:
    def __init__(self) -> None:
        self.updates = 0

    def update(self) -> None:
        self.updates += 1


def test_set_interpolation_matches_cpp_and_notifies() -> None:
    today = Date.from_ymd(5, Month.July, 2002)
    inputs = _CASE["inputs"]
    surface = BlackVarianceSurface(
        reference_date=today,
        calendar=TARGET(),
        dates=[today + d for d in inputs["days"]],
        strikes=inputs["strikes"],
        black_vol_matrix=np.array(inputs["vols"]),
        day_counter=Actual365Fixed(),
    )
    observer = _Count()
    surface.register_with(observer)

    def variances() -> list[float]:
        return [surface.black_variance_at_time(t, strike, extrapolate=True) for t, strike in inputs["points"]]

    expected = _CASE["expected"]
    assert variances() == expected["at_start"]
    surface.set_interpolation(Bicubic())
    assert observer.updates == 1
    assert variances() == expected["bicubic"]
    surface.set_interpolation(Bilinear())
    assert variances() == expected["bilinear"]
    surface.set_interpolation(Bicubic())
    surface.set_interpolation()
    assert variances() == expected["bilinear"]
    assert observer.updates == 4
