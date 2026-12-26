"""Term structures: implied, spreaded and composite curves.

# C++ parity: test-suite/termstructures.cpp (v1.44.1).
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from pquantlib.currencies.currency import Currency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.math.closeness import close
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.forward_flat import ForwardFlatInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_interpolation import LogLinear
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.composite_zero_yield_structure import CompositeZeroYieldStructure
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.forward_spreaded_term_structure import ForwardSpreadedTermStructure
from pquantlib.termstructures.yield_.implied_term_structure import ImpliedTermStructure
from pquantlib.termstructures.yield_.interpolated_forward_curve import InterpolatedForwardCurve
from pquantlib.termstructures.yield_.piecewise_forward_spreaded_term_structure import (
    InterpolatedPiecewiseForwardSpreadedTermStructure,
)
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.termstructures.yield_.zero_spreaded_term_structure import ZeroSpreadedTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import Flag

_CONTINUOUS = Compounding.Continuous
_NO_FREQUENCY = Frequency.NoFrequency
_DEPOSITS = [(1, 4.581), (2, 4.573), (3, 4.557), (6, 4.496), (9, 4.490)]
_SWAPS = [(1, 4.54), (5, 4.99), (10, 5.47), (20, 5.89), (30, 5.96)]


class CommonVars:
    def __init__(self) -> None:
        self.calendar = TARGET()
        self.settlement_days = 2
        self.today = self.calendar.adjust(Date.todays_date())
        ObservableSettings().evaluation_date = self.today
        self.settlement = self.calendar.advance(self.today, self.settlement_days, TimeUnit.Days)
        index = IborIndex(
            "dummy", Period(6, TimeUnit.Months), self.settlement_days, Currency(), self.calendar,
            BusinessDayConvention.ModifiedFollowing, False, Actual360(),
        )  # fmt: skip
        instruments: list[DepositRateHelper | SwapRateHelper] = [
            DepositRateHelper(
                rate / 100, Period(n, TimeUnit.Months), self.settlement_days, self.calendar,
                BusinessDayConvention.ModifiedFollowing, True, Actual360(),
            )
            for n, rate in _DEPOSITS
        ]  # fmt: skip
        instruments += [
            SwapRateHelper(
                rate / 100, Period(n, TimeUnit.Years), self.calendar, Frequency.Annual,
                BusinessDayConvention.Unadjusted, Thirty360(Convention.BondBasis), index,
            )
            for n, rate in _SWAPS
        ]  # fmt: skip
        self.term_structure = PiecewiseYieldCurve(
            Discount, self.settlement, instruments, Actual360(), interpolator=LogLinear()
        )
        self.dummy_term_structure = PiecewiseYieldCurve(
            Discount, self.settlement, instruments, Actual360(), interpolator=LogLinear()
        )

    def in_days(self, n: int) -> Date:
        """Business days from today."""
        return self.calendar.advance(self.today, n, TimeUnit.Days)


def _moving_flat_curve(settlement_days: int, rate: SimpleQuote) -> FlatForward:
    return FlatForward(None, rate, Actual360(), settlement_days=settlement_days, calendar=NullCalendar())


def test_reference_change() -> None:
    common = CommonVars()
    flat_rate = SimpleQuote()
    curve = _moving_flat_curve(common.settlement_days, flat_rate)
    flat_rate.set_value(0.03)
    days = [10, 30, 60, 120, 360, 720]
    expected = [curve.discount(common.today + n) for n in days]

    ObservableSettings().evaluation_date = common.today + 30
    calculated = [curve.discount(common.today + 30 + n) for n in days]
    errors = [
        f"discount at {n} days: before date change {e}, after date change {c}"
        for n, e, c in zip(days, expected, calculated, strict=True)
        if not close(e, c)
    ]
    assert not errors, "\n".join(errors)


def test_implied() -> None:
    common = CommonVars()
    flat_rate = SimpleQuote()
    curve = _moving_flat_curve(common.settlement_days, flat_rate)
    new_today = common.today + Period(3, TimeUnit.Years)
    new_settlement = common.calendar.advance(new_today, common.settlement_days, TimeUnit.Days)
    test_date = new_settlement + Period(5, TimeUnit.Years)
    implied = ImpliedTermStructure(curve, new_settlement)
    errors: list[str] = []
    for i in range(1, 4):
        flat_rate.set_value(i / 100.0)
        base_discount = curve.discount(new_settlement)
        discount = curve.discount(test_date)
        calculated = base_discount * implied.discount(test_date)
        if not abs(discount - calculated) <= 1.0e-10:
            errors.append(f"{i} %: calculated {calculated}, expected {discount}")
    assert not errors, "\n".join(errors)


def test_implied_obs() -> None:
    common = CommonVars()
    new_today = common.today + Period(3, TimeUnit.Years)
    new_settlement = common.calendar.advance(new_today, common.settlement_days, TimeUnit.Days)
    link = RelinkableYieldTermStructure()
    implied = ImpliedTermStructure(link, new_settlement)
    flag = Flag()
    implied.register_with(flag)
    link.link_to(common.term_structure)
    assert flag.is_up(), "observer was not notified of term structure change"


def test_f_spreaded() -> None:
    curve = CommonVars().term_structure
    spread = SimpleQuote(0.01)
    spreaded = ForwardSpreadedTermStructure(curve, spread)
    test_date = curve.reference_date() + Period(5, TimeUnit.Years)

    def forward(ts: YieldTermStructure) -> float:
        return ts.forward_rate(
            test_date, test_date, _CONTINUOUS, _NO_FREQUENCY, result_day_counter=ts.day_counter()
        ).rate()

    assert abs(forward(curve) - (forward(spreaded) - spread.value())) <= 1.0e-10


def test_f_spreaded_obs() -> None:
    _check_observability(ForwardSpreadedTermStructure, RelinkableYieldTermStructure(), CommonVars())


def test_z_spreaded() -> None:
    curve = CommonVars().term_structure
    spread = SimpleQuote(0.01)
    spreaded = ZeroSpreadedTermStructure(curve, spread)
    test_date = curve.reference_date() + Period(5, TimeUnit.Years)

    def zero(ts: YieldTermStructure) -> float:
        return ts.zero_rate(test_date, _CONTINUOUS, _NO_FREQUENCY, result_day_counter=curve.day_counter()).rate()

    assert abs(zero(curve) - (zero(spreaded) - spread.value())) <= 1.0e-10


def test_z_spreaded_obs() -> None:
    common = CommonVars()
    _check_observability(ZeroSpreadedTermStructure, RelinkableYieldTermStructure(common.dummy_term_structure), common)


def _check_observability(
    curve_type: Callable[[YieldTermStructure, SimpleQuote], YieldTermStructure],
    link: RelinkableYieldTermStructure,
    common: CommonVars,
) -> None:
    spread = SimpleQuote(0.01)
    spreaded = curve_type(link, spread)
    flag = Flag()
    spreaded.register_with(flag)
    link.link_to(common.term_structure)
    assert flag.is_up(), "observer was not notified of term structure change"
    flag.lower()
    spread.set_value(0.005)
    assert flag.is_up(), "observer was not notified of spread change"


def test_create_with_null_underlying() -> None:
    common = CommonVars()
    underlying = RelinkableYieldTermStructure()
    spreaded = ZeroSpreadedTermStructure(underlying, SimpleQuote(0.01))
    underlying.link_to(common.term_structure)
    assert spreaded.reference_date() == common.settlement


def _forward_spreaded(
    common: CommonVars, spreads: Sequence[tuple[int, float]], interpolator: Any
) -> InterpolatedPiecewiseForwardSpreadedTermStructure:
    return InterpolatedPiecewiseForwardSpreadedTermStructure(
        common.term_structure,
        [SimpleQuote(spread) for _, spread in spreads],
        [common.in_days(n) for n, _ in spreads],
        interpolator,
    )


def _instantaneous_forward(ts: YieldTermStructure, t: float) -> float:
    return ts.forward_rate(t, t, _CONTINUOUS, _NO_FREQUENCY, extrapolate=True).rate()


def test_linear_interpolation_spreaded_forward_rate() -> None:
    common = CommonVars()
    spreaded = _forward_spreaded(common, [(100, 0.02), (150, 0.03)], LinearInterpolation)
    day_counter = common.term_structure.day_counter()
    time0, time1, time2 = (day_counter.year_fraction(common.settlement, common.in_days(n)) for n in (100, 150, 120))
    m = (0.03 - 0.02) / (time1 - time0)
    expected = _instantaneous_forward(common.term_structure, time2) + (m * (time2 - time0) + 0.02)
    assert abs(_instantaneous_forward(spreaded, time2) - expected) <= 1e-9


def test_forward_flat_interpolation_spreaded_forward_rate() -> None:
    common = CommonVars()
    spreaded = _forward_spreaded(common, [(75, 0.02), (260, 0.03)], ForwardFlatInterpolation)
    t = common.term_structure.day_counter().year_fraction(common.today, common.in_days(100))
    expected = _instantaneous_forward(common.term_structure, t) + 0.02
    assert abs(_instantaneous_forward(spreaded, t) - expected) <= 1e-9


def test_backward_flat_interpolation_spreaded_forward_rate() -> None:
    common = CommonVars()
    spreaded = _forward_spreaded(common, [(100, 0.02), (200, 0.03), (300, 0.04)], BackwardFlatInterpolation)
    t = common.term_structure.day_counter().year_fraction(common.today, common.in_days(110))
    expected = _instantaneous_forward(common.term_structure, t) + 0.03
    assert abs(_instantaneous_forward(spreaded, t) - expected) <= 1e-9


def test_backward_flat_interpolation_zero_rate() -> None:
    common = CommonVars()
    spreads = [(100, 0.02), (200, 0.03), (300, 0.04)]
    spreaded = _forward_spreaded(common, spreads, BackwardFlatInterpolation)
    curve = common.term_structure
    day_counter = curve.day_counter()
    interpolation = BackwardFlatInterpolation(
        np.array([day_counter.year_fraction(curve.reference_date(), common.in_days(n)) for n, _ in spreads]),
        np.array([spread for _, spread in spreads]),
    )
    t = day_counter.year_fraction(common.today, common.in_days(110))
    non_spreaded = curve.zero_rate(t, _CONTINUOUS, _NO_FREQUENCY, extrapolate=True).rate()
    expected = non_spreaded + interpolation.primitive(t, allow_extrapolation=True) / t
    calculated = spreaded.zero_rate(t, _CONTINUOUS, _NO_FREQUENCY, extrapolate=True).rate()
    assert abs(calculated - expected) <= 1e-9


def test_link_to_null_underlying() -> None:
    common = CommonVars()
    underlying = RelinkableYieldTermStructure(common.term_structure)
    spreaded = ZeroSpreadedTermStructure(underlying, SimpleQuote(0.01))
    assert spreaded.reference_date() == common.settlement
    # The curve no longer works, but nothing raises as long as it is not asked.
    underlying.reset()


def test_composite_zero_yield_structures() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(10, Month.November, 2017)
    curve1 = _forward_curve(
        [
            ((10, 11, 2017), 0.0655823213132524), ((13, 11, 2017), 0.0655823213132524),
            ((12, 2, 2018), 0.0699455024156877), ((10, 5, 2018), 0.0799107139233497),
            ((10, 8, 2018), 0.0813931951022577), ((12, 11, 2018), 0.0841615820666691),
            ((21, 12, 2018), 0.0501297919004145), ((15, 1, 2020), 0.0823483583439658),
            ((31, 3, 2021), 0.0860720030924466), ((28, 2, 2023), 0.0922887604375688),
            ((21, 12, 2026), 0.10588902278996), ((31, 1, 2030), 0.117021968693922),
            ((28, 2, 2031), 0.109824660896137), ((31, 3, 2036), 0.109231572878364),
            ((28, 2, 2041), 0.119218123236241), ((28, 2, 2048), 0.128647300167664),
            ((31, 12, 2141), 0.0506086995288751),
        ]
    )  # fmt: skip
    curve2 = _forward_curve(
        [
            ((10, 11, 2017), 0.056656806197189), ((13, 11, 2017), 0.056656806197189),
            ((11, 12, 2017), 0.0419541633454473), ((12, 2, 2018), 0.0286681050019797),
            ((10, 5, 2018), 0.0148840226959593), ((31, 1, 2022), 0.0246680238374363),
            ((7, 12, 2023), 0.0255349067810599), ((31, 1, 2025), 0.0298907184711927),
            ((31, 3, 2028), 0.0263943927922053), ((7, 12, 2033), 0.0291924526539802),
            ((1, 2, 2038), 0.0270049276163556), ((2, 4, 2046), 0.028775807327614),
            ((2, 1, 2051), 0.0293567711641792), ((31, 12, 2141), 0.010518655099659),
        ]
    )  # fmt: skip
    compound_curve = CompositeZeroYieldStructure(curve1, curve2, operator.sub)
    expected_rates = [
        ((10, 11, 2017), 0.00892551511527986), ((15, 12, 2017), 0.0278755322562788),
        ((15, 6, 2018), 0.0512001768603456), ((15, 9, 2029), 0.0729941474263546),
        ((15, 9, 2038), 0.0778333309498459), ((15, 3, 2046), 0.0828451659139004),
        ((15, 12, 2141), 0.0503573807521742),
    ]  # fmt: skip
    errors: list[str] = []
    for (day, month, year), expected in expected_rates:
        date = Date.from_ymd(day, Month(month), year)
        actual = compound_curve.zero_rate(date, _CONTINUOUS, result_day_counter=Actual365Fixed()).rate()
        if not abs(actual - expected) <= 1.0e-10:
            errors.append(f"{date}: calculated {actual}, expected {expected}")
    assert not errors, "\n".join(errors)


def _forward_curve(nodes: Sequence[tuple[tuple[int, int, int], float]]) -> InterpolatedForwardCurve:
    return InterpolatedForwardCurve(
        [Date.from_ymd(day, Month(month), year) for (day, month, year), _ in nodes],
        [rate for _, rate in nodes],
        Actual365Fixed(),
        NullCalendar(),
    )


def test_null_time_to_reference() -> None:
    day_count = Thirty360(Convention.BondBasis)
    curve = FlatForward.from_rate(Date.from_ymd(30, Month.August, 2023), 0.02, day_count)
    # The time between August 30th and 31st is zero for 30/360.
    date = Date.from_ymd(31, Month.August, 2023)
    calculated = curve.zero_rate(date, _CONTINUOUS, result_day_counter=day_count).rate()
    assert abs(calculated - 0.02) <= 1.0e-10
