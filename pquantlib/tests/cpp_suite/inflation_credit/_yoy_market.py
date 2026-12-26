"""The market of the caps, floors and capped coupons on year-on-year inflation.

# C++ parity: ``CommonVars``, which test-suite/inflationcapfloor and test-suite/inflationcapflooredcoupon have in common
# (v1.44.1).
"""

from __future__ import annotations

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.yoy_inflation_leg import YoYInflationLeg
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.inflation.cpi import CPI
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.year_on_year_inflation_swap import YearOnYearInflationSwap
from pquantlib.instruments.yoy_inflation_capfloor import (
    YoYInflationCap,
    YoYInflationCapFloor,
    YoYInflationFloor,
)
from pquantlib.pricingengines.inflation.yoy_inflation_capfloor_engine import (
    YoYInflationBachelierCapFloorEngine,
    YoYInflationBlackCapFloorEngine,
    YoYInflationCapFloorEngine,
    YoYInflationUnitDisplacedBlackCapFloorEngine,
)
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.inflation.inflation_helpers import YearOnYearInflationSwapHelper
from pquantlib.termstructures.inflation.piecewise_yoy_inflation_curve import PiecewiseYoYInflationCurve
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import date, set_evaluation_date

ENGINES: tuple[type[YoYInflationCapFloorEngine], ...] = (
    YoYInflationBlackCapFloorEngine,
    YoYInflationUnitDisplacedBlackCapFloorEngine,
    YoYInflationBachelierCapFloorEngine,
)
LENGTHS = (1, 2, 3, 5, 7, 10, 15, 20)
VOLATILITIES = (0.001, 0.005, 0.010, 0.015, 0.020)  # usually very low for year-on-year inflation

_AUG = Month.August
_UNADJUSTED = BusinessDayConvention.Unadjusted
# fmt: off
_FIXINGS = [
    189.9, 189.9, 189.6, 190.5, 191.6, 192.0,
    192.2, 192.2, 192.6, 193.1, 193.3, 193.6,
    194.1, 193.4, 194.2, 195.0, 196.5, 197.7,
    198.5, 198.5, 199.2, 200.1, 200.4, 201.1,
    202.7, 201.6, 203.1, 204.4, 205.4, 206.2,
    207.3, -999.0, -999.0,
]
# Some dates are on holidays, but the payment calendar rolls them.
_YOY_DATA = [
    (date(13, _AUG, 2008), 2.95), (date(13, _AUG, 2009), 2.95), (date(13, _AUG, 2010), 2.93),
    (date(15, _AUG, 2011), 2.955), (date(13, _AUG, 2012), 2.945), (date(13, _AUG, 2013), 2.985),
    (date(13, _AUG, 2014), 3.01), (date(13, _AUG, 2015), 3.035), (date(13, _AUG, 2016), 3.055),
    (date(13, _AUG, 2017), 3.075), (date(13, _AUG, 2019), 3.105), (date(15, _AUG, 2022), 3.135),
    (date(13, _AUG, 2027), 3.155), (date(13, _AUG, 2032), 3.145), (date(13, _AUG, 2037), 3.145),
]
# fmt: on


class YoYMarket:
    def __init__(self) -> None:
        self.frequency = Frequency.Annual
        self.nominal = 1000000.0
        self.calendar = UnitedKingdom()
        self.convention = BusinessDayConvention.ModifiedFollowing
        today = date(13, _AUG, 2007)
        self.evaluation_date = self.calendar.adjust(today)
        set_evaluation_date(self.evaluation_date)
        self.settlement_days = 0
        self.settlement = self.calendar.advance(today, self.settlement_days, TimeUnit.Days)
        self.day_counter = Thirty360(Convention.BondBasis)
        # C++ sets a local variable of this name, so only the helpers of the curve have a lag of two months.
        self.observation_lag = Period(0, TimeUnit.Days)

        rpi_schedule = (
            MakeSchedule()
            .from_date(date(1, Month.January, 2005))
            .to(today)
            .with_tenor(Period(1, TimeUnit.Months))
            .with_calendar(self.calendar)
            .with_convention(self.convention)
            .build()
        )
        rpi = UKRPI()
        for d, fixing in zip(rpi_schedule.dates, _FIXINGS, strict=True):
            rpi.add_fixing(d, fixing)
        index = YoYInflationIndex.from_underlying(rpi)
        self.nominal_curve = FlatForward.from_rate(
            self.evaluation_date, 0.05, ActualActual(ActualActualConvention.ISDA)
        )
        helpers = [
            YearOnYearInflationSwapHelper(
                SimpleQuote(rate / 100.0),
                Period(2, TimeUnit.Months),
                maturity,
                self.calendar,
                self.convention,
                self.day_counter,
                index,
                CPI.Flat,
                self.nominal_curve,
            )
            for maturity, rate in _YOY_DATA
        ]
        self.yoy_curve = PiecewiseYoYInflationCurve(
            self.evaluation_date,
            rpi.last_fixing_date(),
            _YOY_DATA[0][1] / 100.0,
            index.frequency(),
            self.day_counter,
            helpers,
        )
        self.index = YoYInflationIndex.from_underlying(rpi, ts=self.yoy_curve)

    def yoy_schedule(self, start: Date, length: int) -> Schedule:
        end = self.calendar.advance(start, length, TimeUnit.Years, _UNADJUSTED)
        return Schedule.from_rule(
            start,
            end,
            Period.from_frequency(self.frequency),
            self.calendar,
            _UNADJUSTED,
            _UNADJUSTED,
            DateGeneration.Forward,
            False,
        )

    def leg_builder(self, start: Date, length: int) -> YoYInflationLeg:
        return (
            YoYInflationLeg(
                self.yoy_schedule(start, length), self.calendar, self.index, self.observation_lag, CPI.Flat
            )
            .with_notionals(self.nominal)
            .with_payment_day_counter(self.day_counter)
            .with_payment_adjustment(self.convention)
        )

    def volatility(self, volatility: float | Quote) -> ConstantYoYOptionletVolatility:
        return ConstantYoYOptionletVolatility(
            vol=volatility,
            settlement_days=self.settlement_days,
            calendar=self.calendar,
            business_day_convention=self.convention,
            day_counter=self.day_counter,
            observation_lag=self.observation_lag,
            frequency=self.frequency,
            index_is_interpolated=False,
        )

    def engine(self, volatility: float, which: int) -> YoYInflationCapFloorEngine:
        return ENGINES[which](self.index, self.volatility(volatility), self.nominal_curve)

    def cap(self, leg: list[CashFlow], strike: float, volatility: float, which: int) -> YoYInflationCapFloor:
        result = YoYInflationCap(leg, [strike])
        result.set_pricing_engine(self.engine(volatility, which))
        return result

    def floor(self, leg: list[CashFlow], strike: float, volatility: float, which: int) -> YoYInflationCapFloor:
        result = YoYInflationFloor(leg, [strike])
        result.set_pricing_engine(self.engine(volatility, which))
        return result

    def swap(self, length: int, fixed_rate: float) -> YearOnYearInflationSwap:
        """A swap whose legs have the same schedule."""
        start = self.nominal_curve.reference_date()
        schedule = (
            MakeSchedule()
            .from_date(start)
            .to(start + Period(length, TimeUnit.Years))
            .with_tenor(Period(1, TimeUnit.Years))
            .with_calendar(self.calendar)
            .with_convention(_UNADJUSTED)
            .backwards()
            .build()
        )
        result = YearOnYearInflationSwap(
            type_=SwapType.Payer,
            nominal=self.nominal,
            fixed_schedule=schedule,
            fixed_rate=fixed_rate,
            fixed_day_count=self.day_counter,
            yoy_schedule=schedule,
            yoy_index=self.index,
            observation_lag=self.observation_lag,
            interpolation=CPI.Flat,
            spread=0.0,
            yoy_day_count=self.day_counter,
            payment_calendar=self.calendar,
        )
        result.set_pricing_engine(DiscountingSwapEngine(self.nominal_curve))
        return result
