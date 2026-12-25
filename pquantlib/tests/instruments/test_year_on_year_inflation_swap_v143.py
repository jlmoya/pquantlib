"""YearOnYearInflationSwap from its two schedules, against C++.

The leg calendars differ, and one payment falls on a holiday of one of them only.

Reference: migration-harness/references/v143/inflation/yoyswap.json
Probe:     migration-harness/cpp/probes/v143_inflation_yoyswap/probe.cpp
"""

from __future__ import annotations

from typing import Any, cast

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import YYEUHICP
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.year_on_year_inflation_swap import YearOnYearInflationSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit


@pytest.mark.parametrize(
    "case",
    load("v143/inflation/yoyswap")["swaps"],
    ids=lambda c: f"{Date(c['today'])}-{'payer' if c['payer'] else 'receiver'}-{'linear' if c['linear'] else 'flat'}",
)
def test_swap(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = Date(case["today"])
    curve = InterpolatedYoYInflationCurve(
        Date.from_ymd(15, Month.January, 2024),
        [Date.from_ymd(1, Month.October, y) for y in (2023, 2025, 2030)],
        [0.021, 0.024, 0.029],
        Frequency.Monthly,
        Actual365Fixed(),
    )
    index = YYEUHICP(ts=curve)
    for m in range(84):
        index.add_fixing(Date.from_ymd(1, Month(m % 12 + 1), 2023 + m // 12), 0.03 - 0.0001 * m, True)
    start, end = Date.from_ymd(20, Month.January, 2024), Date.from_ymd(20, Month.January, 2030)
    unadjusted, following = BusinessDayConvention.Unadjusted, BusinessDayConvention.Following
    swap = YearOnYearInflationSwap(
        type_=SwapType.Payer if case["payer"] else SwapType.Receiver,
        nominal=1.0e6,
        fixed_schedule=Schedule.from_rule(
            start, end, Period(1, TimeUnit.Years), TARGET(), unadjusted, unadjusted, DateGeneration.Backward, False
        ),
        fixed_rate=0.025,
        fixed_day_count=Thirty360(Convention.BondBasis),
        yoy_schedule=Schedule.from_rule(
            start, end, Period(6, TimeUnit.Months), UnitedKingdom(), following, following, DateGeneration.Forward,
            False,
        ),
        yoy_index=index,
        observation_lag=Period(3, TimeUnit.Months),
        interpolation=InterpolationType.Linear if case["linear"] else InterpolationType.Flat,
        spread=0.0015,
        yoy_day_count=Actual360(),
        payment_calendar=UnitedStates(UnitedStates.Market.Settlement),
        payment_convention=following,
    )
    swap.set_pricing_engine(
        DiscountingSwapEngine(
            FlatForward.from_rate(None, 0.034, Actual365Fixed(), settlement_days=0, calendar=NullCalendar())
        )
    )

    for leg, expected in zip(swap.legs(), case["legs"], strict=True):
        for flow, row in zip(leg, expected, strict=True):
            coupon = cast(Coupon, flow)
            dates = (coupon.date(), coupon.accrual_start_date(), coupon.accrual_end_date())
            assert [d.serial for d in dates] == row[:3]
            tight(coupon.amount(), row[3])
    assert swap.is_expired() == case["expired"]
    for actual, name in ((swap.npv(), "npv"), (swap.fixed_leg_npv(), "fixed_npv"), (swap.yoy_leg_npv(), "yoy_npv")):
        tight(actual, case[name], reason=name)
    if not case["expired"]:
        tight(swap.fair_rate(), case["fair_rate"])
        tight(swap.fair_spread(), case["fair_spread"])
    assert swap.yoy_schedule().size() == 13
