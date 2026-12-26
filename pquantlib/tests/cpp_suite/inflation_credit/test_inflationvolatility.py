"""Volatilities and the curve at the money from a surface of year-on-year cap and floor prices.

``testConstantVolatilityQuoteIsObserved`` is in
``tests/termstructures/volatility/inflation/test_inflation_volatility.py``.

# C++ parity: test-suite/inflationvolatility.cpp (v1.44.1).
"""

from __future__ import annotations

import math

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.inflation.interpolated_yoy_cap_floor_term_price_surface import (
    InterpolatedYoYCapFloorTermPriceSurface,
)
from pquantlib.experimental.inflation.interpolated_yoy_optionlet_stripper import (
    InterpolatedYoYOptionletStripper,
)
from pquantlib.experimental.inflation.k_interpolated_yoy_optionlet_volatility_surface import (
    KInterpolatedYoYOptionletVolatilitySurface,
)
from pquantlib.indexes.inflation.cpi import CPI
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex, inflation_period
from pquantlib.math.interpolations.bicubic_spline import BicubicSpline
from pquantlib.math.interpolations.cubic_interpolation import Cubic
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.pricingengines.inflation.yoy_inflation_capfloor_engine import (
    YoYInflationUnitDisplacedBlackCapFloorEngine,
)
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date, set_evaluation_date

_MODIFIED = BusinessDayConvention.ModifiedFollowing
_EVALUATION_DATE = date(23, Month.November, 2007)
# fmt: off
_NOMINAL_TIMES = [
    0.0109589, 0.0684932, 0.263014, 0.317808, 0.567123, 0.816438,
    1.06575, 1.31507, 1.56438, 2.0137, 3.01918, 4.01644,
    5.01644, 6.01644, 7.01644, 8.01644, 9.02192, 10.0192,
    12.0192, 15.0247, 20.0301, 25.0356, 30.0329, 40.0384,
    50.0466,
]
_NOMINAL_RATES = [
    0.0415600, 0.0426840, 0.0470980, 0.0458506, 0.0449550, 0.0439784,
    0.0431887, 0.0426604, 0.0422925, 0.0424591, 0.0421477, 0.0421853,
    0.0424016, 0.0426969, 0.0430804, 0.0435011, 0.0439368, 0.0443825,
    0.0452589, 0.0463389, 0.0472636, 0.0473401, 0.0470629, 0.0461092,
    0.0450794,
]
# These are not swap rates. The first is the one of the base period, so its time is negative.
_YOY_RATES = [
    0.0237951,
    0.0238749, 0.0240334, 0.0241934, 0.0243567, 0.0245323,
    0.0247213, 0.0249348, 0.0251768, 0.0254337, 0.0257258,
    0.0260217, 0.0263006, 0.0265538, 0.0267803, 0.0269378,
    0.0270608, 0.0271363, 0.0272, 0.0272512, 0.0272927,
    0.027317, 0.0273615, 0.0273811, 0.0274063, 0.0274307,
    0.0274625, 0.027527, 0.0275952, 0.0276734, 0.027794,
]
_MATURITIES = [Period(years, TimeUnit.Years) for years in (3, 5, 7, 10, 15, 20, 30)]
_CAP_STRIKES = [0.02, 0.025, 0.03, 0.035, 0.04, 0.05]
_CAP_PRICES = np.array([
    [116.225, 204.945, 296.285, 434.29, 654.47, 844.775, 1132.33],
    [34.305, 71.575, 114.1, 184.33, 307.595, 421.395, 602.35],
    [6.37, 19.085, 35.635, 66.42, 127.69, 189.685, 296.195],
    [1.325, 5.745, 12.585, 26.945, 58.95, 94.08, 158.985],
    [0.501, 2.37, 5.38, 13.065, 31.91, 53.95, 96.97],
    [0.501, 0.695, 1.47, 4.415, 12.86, 23.75, 46.7],
])
_FLOOR_STRIKES = [-0.01, 0.00, 0.005, 0.01, 0.015, 0.02]
_FLOOR_PRICES = np.array([
    [0.501, 0.851, 2.44, 6.645, 16.23, 26.85, 46.365],
    [0.501, 2.236, 5.555, 13.075, 28.46, 44.525, 73.08],
    [1.025, 3.935, 9.095, 19.64, 39.93, 60.375, 96.02],
    [2.465, 7.885, 16.155, 31.6, 59.34, 86.21, 132.045],
    [6.9, 17.92, 32.085, 56.08, 95.95, 132.85, 194.18],
    [23.52, 47.625, 74.085, 114.355, 175.72, 229.565, 316.285],
])
# fmt: on


def _nominal_date(t: float) -> Date:
    years = math.floor(t)
    days = int((t - years) * 365)
    return _EVALUATION_DATE + Period(years, TimeUnit.Years) + Period(days, TimeUnit.Days)


class _Market:
    """``setup`` and ``setupPriceSurface``, without the curves for the United Kingdom, which no case uses."""

    def __init__(self) -> None:
        set_evaluation_date(_EVALUATION_DATE)
        self.nominal_curve = InterpolatedZeroCurve(
            [_nominal_date(t) for t in _NOMINAL_TIMES],
            _NOMINAL_RATES,
            Actual365Fixed(),
            interpolator=Cubic().interpolate,
        )
        hicp = EUHICP()
        base_date = inflation_period(_EVALUATION_DATE - Period(1, TimeUnit.Months), hicp.frequency())[0]
        # The maturities of the caps are lagged.
        cap_start = TARGET().advance(_EVALUATION_DATE, -2, TimeUnit.Months, _MODIFIED)
        self.yoy_curve = InterpolatedYoYInflationCurve(
            _EVALUATION_DATE,
            [base_date]
            + [TARGET().advance(cap_start, i, TimeUnit.Years, _MODIFIED) for i in range(1, len(_YOY_RATES))],
            _YOY_RATES,
            Frequency.Monthly,
            Actual365Fixed(),
            interpolator=LinearInterpolation,
        )
        self.index = YoYInflationIndex.from_underlying(hicp, ts=self.yoy_curve)
        self.surface = InterpolatedYoYCapFloorTermPriceSurface(
            0,
            Period(3, TimeUnit.Months),
            self.index,
            CPI.Linear,
            self.nominal_curve,
            Actual365Fixed(),
            TARGET(),
            _MODIFIED,
            _CAP_STRIKES,
            _FLOOR_STRIKES,
            _MATURITIES,
            _CAP_PRICES,
            _FLOOR_PRICES,
            BicubicSpline,
            Cubic().interpolate,
        )


def test_yoy_price_surface_to_vol() -> None:
    market = _Market()
    surface = KInterpolatedYoYOptionletVolatilitySurface(
        0,
        TARGET(),
        _MODIFIED,
        Actual365Fixed(),
        market.surface.observation_lag(),
        market.surface,
        # The stripper sets the volatility.
        YoYInflationUnitDisplacedBlackCapFloorEngine(market.index, None, market.nominal_curve),
        InterpolatedYoYOptionletStripper(LinearInterpolation),
        # A constant volatility up to the first maturity would leave arbitrage at the extreme strikes.
        -0.5,
        LinearInterpolation,
    )
    # fmt: off
    expected = {
        1: [0.0129, 0.0094, 0.0083, 0.0073, 0.0064, 0.0058, 0.0042, 0.0046, 0.0053, 0.0064, 0.0098],
        3: [0.0080, 0.0058, 0.0051, 0.0045, 0.0040, 0.0035, 0.0026, 0.0028, 0.0033, 0.0040, 0.0061],
    }
    # fmt: on
    with Checks() as check:
        for years, volatilities in expected.items():
            strikes, calculated = surface.d_slice(surface.base_date() + Period(years, TimeUnit.Years))
            check.equal(len(strikes), len(volatilities), "strikes")
            for strike, volatility, cached in zip(strikes, calculated, volatilities, strict=True):
                check.that(abs(volatility - cached) < 0.0001, years, "years", strike, volatility, cached)


def test_yoy_price_surface_to_atm() -> None:
    surface = _Market().surface
    _, time_rates = surface.atm_yoy_swap_time_rates()
    dates, _ = surface.atm_yoy_swap_date_rates()
    swap_rates = [0.024586, 0.0247575, 0.0249396, 0.0252596, 0.0258498, 0.0262883, 0.0267915]
    yoy_rates = [0.0247659, 0.0251437, 0.0255945, 0.0265015, 0.0280457, 0.0285534, 0.0295884]
    with Checks() as check:
        for name, calculated, expected in (
            ("swap rate of a time", time_rates, swap_rates),
            ("swap rate of a date", [surface.atm_yoy_swap_rate(d) for d in dates], swap_rates),
            ("year-on-year rate", [surface.atm_yoy_rate(d) for d in dates], yoy_rates),
        ):
            check.equal(len(calculated), len(expected), name)
            for maturity, value, cached in zip(_MATURITIES, calculated, expected, strict=True):
                check.that(abs(value - cached) < 2e-5, name, maturity, value, cached)
