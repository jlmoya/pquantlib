"""The price surface of caps and floors on a consumer price index, and the engine that reads it.

# C++ parity: test-suite/inflationcpicapfloor.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np

from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.experimental.inflation.cpi_cap_floor_engines import InterpolatingCPICapFloorEngine
from pquantlib.experimental.inflation.interpolated_cpi_cap_floor_term_price_surface import (
    InterpolatedCPICapFloorTermPriceSurface,
)
from pquantlib.indexes.inflation.cpi import CPI, lagged_fixing
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.cpi_cap_floor import CPICapFloor
from pquantlib.math.interpolations.bilinear import BilinearInterpolation
from pquantlib.payoffs import OptionType
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.inflation.inflation_helpers import ZeroCouponInflationSwapHelper
from pquantlib.termstructures.inflation.piecewise_zero_inflation_curve import PiecewiseZeroInflationCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date, set_evaluation_date

_MAR, _JUN, _JUL, _AUG = Month.March, Month.June, Month.July, Month.August
_SEP, _DEC = Month.September, Month.December
# fmt: off
_FIXINGS = [
    206.1, 207.3, 208.0, 208.9, 209.7, 210.9,
    209.8, 211.4, 212.1, 214.0, 215.1, 216.8,   # 2008
    216.5, 217.2, 218.4, 217.7, 216.0, 212.9,
    210.1, 211.4, 211.3, 211.5, 212.8, 213.4,   # 2009
    213.4, 214.4, 215.3, 216.0, 216.6, 218.0,
    217.9, 219.2, 220.7, 222.8,                 # 2010
]
_NOMINAL_DATA = [
    (date(2, _JUN, 2010), 0.499997), (date(3, _JUN, 2010), 0.524992), (date(8, _JUN, 2010), 0.524974),
    (date(15, _JUN, 2010), 0.549942), (date(22, _JUN, 2010), 0.549913), (date(1, _JUL, 2010), 0.574864),
    (date(2, _AUG, 2010), 0.624668), (date(1, _SEP, 2010), 0.724338), (date(16, _SEP, 2010), 0.769461),
    (date(1, _DEC, 2010), 0.997501), (date(17, _MAR, 2011), 0.916996), (date(16, _JUN, 2011), 0.984339),
    (date(22, _SEP, 2011), 1.06085), (date(22, _DEC, 2011), 1.141788), (date(1, _JUN, 2012), 1.504426),
    (date(3, _JUN, 2013), 1.92064), (date(2, _JUN, 2014), 2.290824), (date(1, _JUN, 2015), 2.614394),
    (date(1, _JUN, 2016), 2.887445), (date(1, _JUN, 2017), 3.122128), (date(1, _JUN, 2018), 3.322511),
    (date(3, _JUN, 2019), 3.483997), (date(1, _JUN, 2020), 3.616896), (date(1, _JUN, 2022), 3.8281),
    (date(2, _JUN, 2025), 4.0341), (date(3, _JUN, 2030), 4.070854), (date(1, _JUN, 2035), 4.023202),
    (date(1, _JUN, 2040), 3.954748), (date(1, _JUN, 2050), 3.870953), (date(1, _JUN, 2060), 3.85298),
    (date(2, _JUN, 2070), 3.757542), (date(3, _JUN, 2080), 3.651379),
]
_ZCIIS_DATA = [
    (2011, 3.087), (2012, 3.12), (2013, 3.059), (2014, 3.11), (2015, 3.15), (2016, 3.207),
    (2017, 3.253), (2018, 3.288), (2019, 3.314), (2020, 3.401), (2022, 3.458), (2025, 3.52),
    (2030, 3.655), (2035, 3.668), (2040, 3.695), (2050, 3.634), (2060, 3.629),
]
_YEARS = (3, 5, 7, 10, 15, 20, 30)
_CAP_STRIKES = [0.03, 0.04, 0.05, 0.06]
_FLOOR_STRIKES = [-0.01, 0.0, 0.01, 0.02]
# in basis points, a row for each maturity
_CAP_PRICES = [
    [227.6, 100.27, 38.8, 14.94], [345.32, 127.9, 40.59, 14.11], [477.95, 170.19, 50.62, 16.88],
    [757.81, 303.95, 107.62, 43.61], [1140.73, 481.89, 168.4, 63.65], [1537.6, 607.72, 172.27, 54.87],
    [2211.67, 839.24, 184.75, 45.03],
]
_FLOOR_PRICES = [
    [15.62, 28.38, 53.61, 104.6], [21.45, 36.73, 66.66, 129.6], [24.45, 42.08, 77.04, 152.24],
    [39.25, 63.52, 109.2, 203.44], [36.82, 63.62, 116.97, 232.73], [39.7, 67.47, 121.79, 238.56],
    [41.48, 73.9, 139.75, 286.75],
]
# fmt: on


class _CommonVars:
    def __init__(self) -> None:
        calendar = UnitedKingdom()
        convention = BusinessDayConvention.ModifiedFollowing
        self.evaluation_date = calendar.adjust(date(1, _JUN, 2010))
        set_evaluation_date(self.evaluation_date)
        day_counter = ActualActual(ActualActualConvention.ISDA)

        rpi = UKRPI()
        rpi_schedule = (
            MakeSchedule()
            .from_date(date(1, _JUL, 2007))
            .to(date(1, Month.April, 2010))
            .with_frequency(Frequency.Monthly)
            .build()
        )
        for d, fixing in zip(rpi_schedule.dates, _FIXINGS, strict=True):
            rpi.add_fixing(d, fixing, True)
        self.nominal_curve = InterpolatedZeroCurve(
            [d for d, _ in _NOMINAL_DATA], [rate / 100.0 for _, rate in _NOMINAL_DATA], day_counter
        )
        self.observation_lag = Period(2, TimeUnit.Months)
        helpers = [
            ZeroCouponInflationSwapHelper(
                SimpleQuote(rate / 100.0),
                self.observation_lag,
                date(1, _JUN, year),
                calendar,
                convention,
                day_counter,
                rpi,
                CPI.Flat,
            )
            for year, rate in _ZCIIS_DATA
        ]
        self.index = UKRPI(
            PiecewiseZeroInflationCurve(
                self.evaluation_date, rpi.last_fixing_date(), rpi.frequency(), day_counter, helpers
            )
        )
        self.maturities = [Period(years, TimeUnit.Years) for years in _YEARS]
        # a row for each strike
        self.cap_prices = np.array(_CAP_PRICES, dtype=np.float64).T / 10000.0
        self.floor_prices = np.array(_FLOOR_PRICES, dtype=np.float64).T / 10000.0
        self.surface = InterpolatedCPICapFloorTermPriceSurface(
            1.0,
            _ZCIIS_DATA[0][1] / 100.0,
            self.observation_lag,
            calendar,
            convention,
            day_counter,
            self.index,
            CPI.Flat,
            self.nominal_curve,
            _CAP_STRIKES,
            _FLOOR_STRIKES,
            self.maturities,
            self.cap_prices,
            self.floor_prices,
            BilinearInterpolation,
        )


def test_cpicapfloorpricesurface() -> None:
    market = _CommonVars()
    surface = market.surface
    with Checks() as check:
        for name, price, strikes, prices in (
            ("floor", surface.floor_price, _FLOOR_STRIKES, market.floor_prices),
            ("cap", surface.cap_price, _CAP_STRIKES, market.cap_prices),
        ):
            for i, strike in enumerate(strikes):
                for j, maturity in enumerate(market.maturities):
                    given, constructed = float(prices[i, j]), price(maturity, strike)
                    check.that(abs(given - constructed) < 1e-7, name, strike, maturity, given, constructed)
        # 1% is below the rate at the money, so this is the price of the floor: 53.61 basis points.
        check.close(
            surface.price(Period(3, TimeUnit.Years), 0.01), float(market.floor_prices[2, 0]), 1e-12, "premium"
        )


def test_cpicapfloorpricer() -> None:
    market = _CommonVars()
    start = market.evaluation_date
    # linear because the surface interpolates
    interpolation = CPI.Linear
    cap = CPICapFloor(
        type_=OptionType.Call,
        nominal=1.0,
        start_date=start,
        base_cpi=lagged_fixing(market.index, start, market.observation_lag, interpolation),
        maturity=start + Period(3, TimeUnit.Years),
        fix_calendar=UnitedKingdom(),
        fix_convention=BusinessDayConvention.Unadjusted,
        pay_calendar=UnitedKingdom(),
        pay_convention=BusinessDayConvention.ModifiedFollowing,
        strike=0.03,
        inflation_index=market.index,
        observation_lag=market.observation_lag,
        observation_interpolation=interpolation,
    )
    cap.set_pricing_engine(InterpolatingCPICapFloorEngine(market.surface))
    cached = float(market.cap_prices[0, 0])
    assert abs(cached - cap.npv()) < 1e-10, (cached, cap.npv())
