"""The swaps in the helpers of inflation curves against C++ v1.44.1, and C++ ``inflation.cpp``, testZeroTermStructure."""

from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from typing import Any

import pytest

from pquantlib.cashflows.zero_inflation_cashflow import ZeroInflationCashFlow
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP, YYEUHICP
from pquantlib.indexes.inflation.inflation_index import inflation_period
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.inflation.inflation_helpers import (
    YearOnYearInflationSwapHelper,
    ZeroCouponInflationSwapHelper,
)
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.inflation.piecewise_zero_inflation_curve import PiecewiseZeroInflationCurve
from pquantlib.termstructures.inflation.seasonality import MultiplicativePriceSeasonality
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/termstructures/inflation/swap/helpers")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)
_END = Date.from_ymd(16, Month.September, 2020)
_NODES = [
    Date.from_ymd(1, Month.June, 2015),
    Date.from_ymd(1, Month.June, 2018),
    Date.from_ymd(1, Month.June, 2026),
]
_RATES = [0.01, 0.03, 0.02]
_LAG = Period(3, TimeUnit.Months)
_BOND = Thirty360(Convention.BondBasis)
_FOLLOWING = BusinessDayConvention.ModifiedFollowing


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


def _zero(start: Date | None) -> tuple[ZeroCouponInflationSwapHelper, Callable[[], list[float]]]:
    index = EUHICP()
    for month in (Month.May, Month.June, Month.July, Month.August):
        index.add_fixing(Date.from_ymd(1, month, 2015), 100.0 + int(month), force_overwrite=True)
    helper = ZeroCouponInflationSwapHelper(
        0.02, _LAG, _END, TARGET(), _FOLLOWING, _BOND, index, InterpolationType.Flat, start_date=start
    )
    helper.set_term_structure(
        InterpolatedZeroInflationCurve(_TODAY, _NODES, _RATES, Frequency.Monthly, Actual365Fixed())
    )

    def values() -> list[float]:
        swap = helper.swap()
        return [swap.fixed_leg_npv(), swap.inflation_leg_npv(), swap.leg_bps(0)]

    return helper, values


def _yoy(start: Date | None) -> tuple[YearOnYearInflationSwapHelper, Callable[[], list[float]]]:
    index = YYEUHICP()
    for month in (Month.May, Month.June, Month.July, Month.August):
        index.add_fixing(Date.from_ymd(1, month, 2015), 0.01, force_overwrite=True)
    helper = YearOnYearInflationSwapHelper(
        0.02, _LAG, _END, TARGET(), _FOLLOWING, _BOND, index, InterpolationType.Flat,
        FlatForward.from_rate(_TODAY, 0.04, Actual365Fixed()), start_date=start,
    )
    helper.set_term_structure(
        InterpolatedYoYInflationCurve(_TODAY, _NODES, _RATES, Frequency.Monthly, Actual365Fixed())
    )

    def values() -> list[float]:
        swap = helper.swap()
        return [swap.fixed_leg_npv(), swap.yoy_leg_npv(), swap.leg_bps(0)]

    return helper, values


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_swaps_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    t, expected = case["inputs"], case["expected"]
    start = Date(t["start"]) if t["start"] else None
    helper, values = _zero(start) if case["name"].startswith("zero/") else _yoy(start)
    flag = _Flag()
    helper.register_with(flag)
    ObservableSettings().evaluation_date = _TODAY + t["move"]
    assert flag.up == expected["told"]
    assert helper.swap().start_date().serial_number() == expected["start"]
    if isinstance(expected["implied"], dict):
        with pytest.raises(LibraryException) as raised:
            helper.implied_quote()
        assert str(raised.value) == expected["implied"]["error"]
    else:
        tight(helper.implied_quote(), expected["implied"])
    for actual, value in zip(values(), expected["values"], strict=True):
        tight(actual, value)


def test_zero_coupon_helper_takes_no_nominal_curve() -> None:
    parameters = signature(ZeroCouponInflationSwapHelper).parameters
    assert list(parameters) == [
        "quote", "observation_lag", "maturity", "calendar", "payment_convention", "day_counter", "index",
        "observation_interpolation", "pillar", "custom_pillar_date", "start_date",
    ]


_FIXINGS = (
    189.9, 189.9, 189.6, 190.5, 191.6, 192.0, 192.2, 192.2, 192.6, 193.1, 193.3, 193.6, 194.1, 193.4, 194.2, 195.0,
    196.5, 197.7, 198.5, 198.5, 199.2, 200.1, 200.4, 201.1, 202.7, 201.6, 203.1, 204.4, 205.4, 206.2, 207.3,
)
_QUOTES = (
    ((13, 2008), 2.93), ((13, 2009), 2.95), ((13, 2010), 2.965), ((15, 2011), 2.98), ((13, 2012), 3.0),
    ((13, 2014), 3.06), ((13, 2017), 3.175), ((13, 2019), 3.243), ((15, 2022), 3.293), ((14, 2027), 3.338),
    ((13, 2032), 3.348), ((15, 2037), 3.348), ((13, 2047), 3.308), ((13, 2057), 3.228),
)
_SEASONALITY = [
    1.003245, 1.000000, 0.999715, 1.000495, 1.000929, 0.998687, 0.995949, 0.994682, 0.995949, 1.000519, 1.003705,
    1.004186,
]


def test_zero_term_structure() -> None:
    """# C++ parity: testZeroTermStructure (inflation.cpp:318-509), with its tolerance of 1e-7 on a notional of 1e6."""
    calendar, eps, basis_point = UnitedKingdom(), 1.0e-7, 1.0e-4
    today = calendar.adjust(Date.from_ymd(13, Month.August, 2007))
    ObservableSettings().evaluation_date = today
    index = UKRPI()
    months = (
        MakeSchedule()
        .from_date(Date.from_ymd(1, Month.January, 2005))
        .to(Date.from_ymd(1, Month.July, 2007))
        .with_frequency(Frequency.Monthly)
        .build()
    )
    for d, value in zip(months.dates, _FIXINGS, strict=True):
        index.add_fixing(d, value)
    quotes = [(Date.from_ymd(day, Month.August, year), rate / 100.0) for (day, year), rate in _QUOTES]
    helpers = [
        ZeroCouponInflationSwapHelper(rate, _LAG, end, calendar, _FOLLOWING, _BOND, index, InterpolationType.Flat)
        for end, rate in quotes
    ]
    first_flow = helpers[0].swap().inflation_leg()[0]
    assert isinstance(first_flow, ZeroInflationCashFlow)
    assert first_flow.fixing_date() == Date.from_ymd(13, Month.May, 2008)
    curve = PiecewiseZeroInflationCurve(today, index.last_fixing_date(), Frequency.Monthly, _BOND, helpers)
    index = UKRPI(ts=curve)
    engine = DiscountingSwapEngine(FlatForward.from_rate(today, 0.05, Actual360()))

    def swap(end: Date, rate: float) -> ZeroCouponInflationSwap:
        s = ZeroCouponInflationSwap(
            type_=SwapType.Payer, nominal=1000000.0, start_date=today, maturity=end, fix_calendar=calendar,
            fix_convention=_FOLLOWING, day_counter=_BOND, fixed_rate=rate, index=index, observation_lag=_LAG,
            observation_interpolation=InterpolationType.Flat,
        )
        s.set_pricing_engine(engine)
        return s

    for end, rate in quotes:
        quoted = swap(end, rate)
        assert abs(quoted.npv()) < eps, end
        bumped = swap(end, rate + basis_point)
        assert abs(quoted.fixed_leg_bps() - (bumped.leg_npv(0) - quoted.leg_npv(0))) < eps, end

    base = curve.base_date()
    base_fixing = index.fixing(base)
    grid = (
        MakeSchedule()
        .from_date(curve.reference_date())
        .to(curve.max_date() - Period(1, TimeUnit.Months))
        .with_tenor(Period(1, TimeUnit.Months))
        .with_calendar(calendar)
        .with_convention(_FOLLOWING)
        .build()
    )
    for d in grid.dates:
        t = curve.day_counter().year_fraction(base, inflation_period(d, index.frequency())[0])
        expected = index.fixing(d, False) if t <= 0 else base_fixing * (1.0 + curve.zero_rate(d)) ** t
        tight(expected, index.fixing(d, True))

    january = Date.from_ymd(31, Month.January, inflation_period(base, index.frequency())[1].year())
    curve.set_seasonality(MultiplicativePriceSeasonality(january, Frequency.Monthly, _SEASONALITY))
    for end, rate in quotes:
        assert abs(swap(end, rate).npv()) < eps, end


def test_nominal_curve_is_not_an_interpolation_choice() -> None:
    legacy_curve: Any = FlatForward(_TODAY, 0.03, Actual365Fixed())
    with pytest.raises(TypeError, match="observation_interpolation"):
        ZeroCouponInflationSwapHelper(
            0.02, _LAG, _END, TARGET(), _FOLLOWING, _BOND, EUHICP(), legacy_curve, start_date=_TODAY
        )
