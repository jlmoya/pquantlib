"""Cases of the C++ test suite for CPI swaps.

# C++ parity: test-suite/inflationcpiswap.cpp (v1.44.1).
"""

from __future__ import annotations

from typing import cast

import pytest

from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.cpi import InterpolationType, lagged_fixing
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.cpi_swap import CPISwap
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.inflation.inflation_helpers import ZeroCouponInflationSwapHelper
from pquantlib.termstructures.inflation.piecewise_zero_inflation_curve import PiecewiseZeroInflationCurve
from pquantlib.termstructures.protocols import IborIndexProtocol
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

_NOV = Month.November
_END = Date.from_ymd(25, _NOV, 2059)
_LAG = Period(2, TimeUnit.Months)
_MODIFIED = BusinessDayConvention.ModifiedFollowing
# fmt: off
_FIXINGS = [
    206.1, 207.3, 208.0, 208.9, 209.7, 210.9,
    209.8, 211.4, 212.1, 214.0, 215.1, 216.8,
    216.5, 217.2, 218.4, 217.7, 216.0, 212.9,
    210.1, 211.4, 211.3, 211.5, 212.8, 213.4,
    213.4, 213.4, 214.4,
]
_NOMINAL_DATA: list[tuple[int, Month, int, float]] = [
    (26, _NOV, 2009, 0.475), (2, Month.December, 2009, 0.47498), (29, Month.December, 2009, 0.49988),
    (25, Month.February, 2010, 0.59955), (18, Month.March, 2010, 0.65361), (25, Month.May, 2010, 0.82830),
    (16, Month.September, 2010, 0.78960), (16, Month.December, 2010, 0.93762), (17, Month.March, 2011, 1.12037),
    (16, Month.June, 2011, 1.31308), (22, Month.September, 2011, 1.52011), (25, _NOV, 2011, 1.78399),
    (26, _NOV, 2012, 2.41170), (25, _NOV, 2013, 2.83935), (25, _NOV, 2014, 3.12888), (25, _NOV, 2015, 3.34298),
    (25, _NOV, 2016, 3.50632), (27, _NOV, 2017, 3.63666), (26, _NOV, 2018, 3.74723), (25, _NOV, 2019, 3.83988),
    (25, _NOV, 2021, 4.00508), (25, _NOV, 2024, 4.16042), (26, _NOV, 2029, 4.15577), (27, _NOV, 2034, 4.04933),
    (25, _NOV, 2039, 3.95217), (25, _NOV, 2049, 3.80932), (25, _NOV, 2059, 3.80849), (25, _NOV, 2069, 3.72677),
    (27, _NOV, 2079, 3.63082),
]
_ZCIIS_DATA: list[tuple[int, int, float]] = [
    (25, 2010, 3.0495), (25, 2011, 2.93), (26, 2012, 2.9795), (25, 2013, 3.029), (25, 2014, 3.1425),
    (25, 2015, 3.211), (25, 2016, 3.2675), (25, 2017, 3.3625), (25, 2018, 3.405), (25, 2019, 3.48),
    (25, 2021, 3.576), (25, 2024, 3.649), (26, 2029, 3.751), (27, 2034, 3.77225), (25, 2039, 3.77),
    (25, 2049, 3.734), (25, 2059, 3.714),
]
# fmt: on


class _CommonVars:
    """# C++ parity: ``CommonVars`` (inflationcpiswap.cpp:78-241)."""

    def __init__(self) -> None:
        calendar = UnitedKingdom()
        self.today = calendar.adjust(Date.from_ymd(25, _NOV, 2009))
        ObservableSettings().evaluation_date = self.today
        day_counter = ActualActual(ActualActualConvention.ISDA)

        index = UKRPI()
        fixing_dates = (
            MakeSchedule()
            .from_date(Date.from_ymd(1, Month.July, 2007))
            .to(Date.from_ymd(1, Month.September, 2009))
            .with_frequency(Frequency.Monthly)
            .build()
        )
        for i in range(len(fixing_dates)):
            index.add_fixing(fixing_dates[i], _FIXINGS[i], True)

        self.nominal_curve = InterpolatedZeroCurve(
            [Date.from_ymd(d, m, y) for d, m, y, _ in _NOMINAL_DATA],
            [rate / 100.0 for *_, rate in _NOMINAL_DATA],
            day_counter,
        )
        helpers = [
            ZeroCouponInflationSwapHelper(
                rate / 100.0,
                _LAG,
                Date.from_ymd(d, _NOV, y),
                calendar,
                _MODIFIED,
                day_counter,
                index,
                InterpolationType.Flat,
            )
            for d, y, rate in _ZCIIS_DATA
        ]
        self.index = UKRPI(
            PiecewiseZeroInflationCurve(
                self.today, index.last_fixing_date(), index.frequency(), day_counter, helpers
            )
        )

    def make_swap(self, nominal: float) -> CPISwap:
        """Only the notionals: neither leg has a coupon, an index or a day counter."""
        no_day_counter = cast(DayCounter, None)
        end = Schedule([_END], calendar=UnitedKingdom(), convention=_MODIFIED)
        swap = CPISwap(
            type_=SwapType.Payer,
            nominal=nominal,
            subtract_inflation_nominal=True,
            spread=0.0,
            float_day_count=no_day_counter,
            float_schedule=end,
            float_payment_roll=_MODIFIED,
            fixing_days=0,
            float_index=cast(IborIndexProtocol, None),
            fixed_rate=0.1,
            base_cpi=lagged_fixing(self.index, self.today, _LAG, InterpolationType.Flat),
            fixed_day_count=no_day_counter,
            fixed_schedule=end,
            fixed_payment_roll=_MODIFIED,
            observation_lag=_LAG,
            fixed_index=self.index,
            observation_interpolation=InterpolationType.Flat,
        )
        swap.set_pricing_engine(DiscountingSwapEngine(self.nominal_curve))
        return swap


def test_zero_bps_fair_rate_and_spread() -> None:
    swap = _CommonVars().make_swap(0.0)
    assert not swap.is_expired()
    assert swap.leg_bps(0) == 0.0
    assert swap.leg_bps(1) == 0.0
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_rate()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_spread()


def test_expired_swap_fair_rate_and_spread() -> None:
    swap = _CommonVars().make_swap(1000000.0)
    ObservableSettings().evaluation_date = _END + Period(1, TimeUnit.Years)
    assert swap.is_expired()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_rate()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_spread()
