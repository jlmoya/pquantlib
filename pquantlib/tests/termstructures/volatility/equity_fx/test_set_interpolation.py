"""``set_interpolation`` of the volatilities that C++ lets one interpolate differently: values and notifications.

Reference: ``migration-harness/cpp/probes/java/termstructures/volatility/equityfx/set_interpolation_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.volatility.extended_black_variance_curve import ExtendedBlackVarianceCurve
from pquantlib.experimental.volatility.extended_black_variance_surface import ExtendedBlackVarianceSurface
from pquantlib.math.interpolations.bicubic_spline import Bicubic
from pquantlib.math.interpolations.bilinear import Bilinear
from pquantlib.math.interpolations.cubic_interpolation import Cubic, DerivativeApprox
from pquantlib.math.interpolations.linear import Linear
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check

_CASES: dict[str, Any] = {
    c["name"]: c["expected"]
    for c in load("java/termstructures/volatility/equityfx/set/interpolation")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DATES = [_TODAY + 90, _TODAY + 365, _TODAY + 730, _TODAY + 1500]
_STRIKES = [80.0, 95.0, 110.0, 130.0]
_VOLS = [[0.36, 0.33, 0.31, 0.29], [0.30, 0.28, 0.27, 0.26], [0.27, 0.26, 0.25, 0.25], [0.28, 0.27, 0.26, 0.25]]
_POINTS = [(0.1, 85.0), (0.5, 100.0), (1.0, 120.0), (1.7, 70.0), (3.0, 140.0), (5.0, 100.0)]
_DC = Actual365Fixed()


class _Counter:
    def __init__(self) -> None:
        self._notified = 0

    def update(self) -> None:
        self._notified += 1

    def state(self, values: Callable[[], list[float]]) -> dict[str, Any]:
        n, self._notified = self._notified, 0
        return {"notified": n, "values": values()}


def test_extended_variance_curve() -> None:
    quotes = [SimpleQuote(v) for v in (0.30, 0.26, 0.24, 0.23)]
    curve = ExtendedBlackVarianceCurve(reference_date=_TODAY, dates=_DATES, volatilities=quotes, day_counter=_DC)
    counter = _Counter()
    curve.register_with(counter)

    def values() -> list[float]:
        return [curve.black_variance_at_time(t, 100.0, extrapolate=True) for t in (0.1, 0.5, 1.7, 3.0, 5.0)]

    found = {"default": counter.state(values)}
    curve.set_interpolation(Cubic())
    found["other"] = counter.state(values)
    quotes[1].set_value(0.27)
    found["quote"] = counter.state(values)
    curve.set_interpolation(Cubic(DerivativeApprox.Spline, True))
    found["with arguments"] = counter.state(values)
    curve.set_interpolation(Linear())
    found["default again"] = counter.state(values)
    check(found, _CASES["extended variance curve"])


def test_extended_variance_surface() -> None:
    quotes = [[SimpleQuote(v) for v in row] for row in _VOLS]
    surface = ExtendedBlackVarianceSurface(
        reference_date=_TODAY, calendar=TARGET(), dates=_DATES, strikes=_STRIKES, vol_matrix=quotes, day_counter=_DC
    )
    counter = _Counter()
    surface.register_with(counter)

    def values() -> list[float]:
        return [surface.black_variance_at_time(t, k, extrapolate=True) for t, k in _POINTS]

    found = {"default": counter.state(values)}
    surface.set_interpolation(Bicubic())
    found["other"] = counter.state(values)
    quotes[1][1].set_value(0.29)
    found["quote"] = counter.state(values)
    surface.set_interpolation(Bilinear())
    found["default again"] = counter.state(values)
    check(found, _CASES["extended variance surface"])


def test_fixed_local_vol_surface() -> None:
    surface = FixedLocalVolSurface.from_dates(
        reference_date=_TODAY, dates=_DATES, strikes=_STRIKES, local_vol_matrix=np.array(_VOLS), day_counter=_DC
    )
    counter = _Counter()
    surface.register_with(counter)

    def values() -> list[float]:
        return [surface.local_vol_at_time(t, k, extrapolate=True) for t, k in _POINTS]

    found = {"default": counter.state(values)}
    surface.set_interpolation(Cubic())
    found["other"] = counter.state(values)
    surface.set_interpolation(Cubic(DerivativeApprox.Spline, True))
    found["with arguments"] = counter.state(values)
    surface.set_interpolation(Linear())
    found["default again"] = counter.state(values)
    check(found, _CASES["fixed local volatility surface"])
