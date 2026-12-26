"""Cases of the C++ test suite for year-on-year inflation swaps.

# C++ parity: test-suite/inflation.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.year_on_year_inflation_swap import YearOnYearInflationSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit

_MATURITY = Date.from_ymd(13, Month.August, 2012)
# fmt: off
_FIXINGS = [
    189.9, 189.9, 189.6, 190.5, 191.6, 192.0, 192.2, 192.2, 192.6, 193.1,
    193.3, 193.6, 194.1, 193.4, 194.2, 195.0, 196.5, 197.7, 198.5, 198.5,
    199.2, 200.1, 200.4, 201.1, 202.7, 201.6, 203.1, 204.4, 205.4, 206.2,
    207.3,
]
# fmt: on


def _swap(nominal: float) -> YearOnYearInflationSwap:
    calendar = UnitedKingdom()
    today = calendar.adjust(Date.from_ymd(13, Month.August, 2007))
    ObservableSettings().evaluation_date = today

    rpi = UKRPI()
    fixing_dates = (
        MakeSchedule()
        .from_date(Date.from_ymd(1, Month.January, 2005))
        .to(Date.from_ymd(1, Month.July, 2007))
        .with_tenor(Period(1, TimeUnit.Months))
        .with_calendar(calendar)
        .with_convention(BusinessDayConvention.ModifiedFollowing)
        .build()
    )
    for i, fixing in enumerate(_FIXINGS):
        rpi.add_fixing(fixing_dates[i], fixing)

    nominal_curve = FlatForward.from_rate(Date.from_ymd(13, Month.August, 2007), 0.05, Actual360())
    day_counter = Thirty360(Convention.BondBasis)
    yoy_curve = InterpolatedYoYInflationCurve(
        today, [today, _MATURITY], [0.03, 0.03], Frequency.Monthly, day_counter
    )
    yoy_curve.enable_extrapolation()

    schedule = (
        MakeSchedule()
        .from_date(nominal_curve.reference_date())
        .to(_MATURITY)
        .with_convention(BusinessDayConvention.Unadjusted)
        .with_calendar(calendar)
        .with_tenor(Period(1, TimeUnit.Years))
        .backwards()
        .build()
    )
    swap = YearOnYearInflationSwap(
        type_=SwapType.Payer,
        nominal=nominal,
        fixed_schedule=schedule,
        fixed_rate=0.03,
        fixed_day_count=day_counter,
        yoy_schedule=schedule,
        yoy_index=YoYInflationIndex.from_underlying(rpi, ts=yoy_curve),
        observation_lag=Period(2, TimeUnit.Months),
        interpolation=InterpolationType.Flat,
        spread=0.0,
        yoy_day_count=day_counter,
        payment_calendar=UnitedKingdom(),
    )
    swap.set_pricing_engine(DiscountingSwapEngine(nominal_curve))
    return swap


def test_zero_bps_yoy_inflation_swap_fair_rate_and_spread() -> None:
    swap = _swap(nominal=0.0)
    assert not swap.is_expired()
    assert swap.leg_bps(0) == 0.0
    assert swap.leg_bps(1) == 0.0
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_rate()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_spread()


def test_expired_yoy_inflation_swap_fair_rate_and_spread() -> None:
    swap = _swap(nominal=1000000.0)
    ObservableSettings().evaluation_date = _MATURITY + Period(1, TimeUnit.Years)
    assert swap.is_expired()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_rate()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_spread()
