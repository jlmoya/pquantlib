"""Fair values, monotonicity, cached values, dates and notifications of vanilla swaps.

# C++ parity: test-suite/swap.cpp (v1.44.1).

Its other cases are in ``tests/instruments/test_vanilla_swap_cpp.py``.
"""

from __future__ import annotations

import math
from itertools import pairwise

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.currencies.asia import TWDCurrency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.bbsw import Bbsw
from pquantlib.indexes.ibor.euribor import Euribor, Euribor6M
from pquantlib.indexes.ibor.gbp_libor import GBPLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.swap import Swap, SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.taiwan import Taiwan
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import Flag, flat_rate

_D, _M, _Y = TimeUnit.Days, TimeUnit.Months, TimeUnit.Years
_LENGTHS = [1, 2, 5, 10, 20]


class _CommonVars:
    """# C++ parity: ``CommonVars``. The port has no relinkable handle: ``link_to`` makes the index on the new curve."""

    def __init__(self) -> None:
        self.nominal = 100.0
        self.settlement_days = 2
        self.fixed_convention = BusinessDayConvention.Unadjusted
        self.floating_convention = BusinessDayConvention.ModifiedFollowing
        self.fixed_frequency = Frequency.Annual
        self.floating_frequency = Frequency.Semiannual
        self.fixed_day_count = Thirty360(Convention.BondBasis)
        self.calendar = Euribor(Period.from_frequency(self.floating_frequency)).fixing_calendar()
        self.today = self.calendar.adjust(ObservableSettings().evaluation_date_or_today())
        self.settlement = self.calendar.advance(self.today, self.settlement_days, _D)
        self.link_to(flat_rate(0.05, Actual365Fixed(), self.settlement))

    def link_to(self, curve: FlatForward) -> None:
        self.term_structure = curve
        self.index = Euribor(Period.from_frequency(self.floating_frequency), curve)

    def make_swap(
        self,
        length: int,
        fixed_rate: float,
        floating_spread: float,
        rule: DateGeneration = DateGeneration.Forward,
    ) -> VanillaSwap:
        maturity = self.calendar.advance(self.settlement, length, _Y, self.floating_convention)
        fixed_schedule, float_schedule = (
            Schedule.from_rule(
                self.settlement,
                maturity,
                Period.from_frequency(frequency),
                self.calendar,
                convention,
                convention,
                rule,
                False,
            )
            for frequency, convention in (
                (self.fixed_frequency, self.fixed_convention),
                (self.floating_frequency, self.floating_convention),
            )
        )
        swap = VanillaSwap(
            SwapType.Payer,
            self.nominal,
            fixed_schedule,
            fixed_rate,
            self.fixed_day_count,
            float_schedule,
            self.index,
            floating_spread,
            self.index.day_counter(),
        )
        swap.set_pricing_engine(DiscountingSwapEngine(self.term_structure))
        return swap


def test_fair_rate() -> None:
    v = _CommonVars()
    errors: list[str] = []
    for length in _LENGTHS:
        for spread in (-0.001, -0.01, 0.0, 0.01, 0.001):
            swap = v.make_swap(length, 0.0, spread)
            swap = v.make_swap(length, swap.fair_rate(), spread)
            if abs(swap.npv()) > 1.0e-10:
                errors.append(f"{length} years, spread {spread}: value {swap.npv()} with the fair rate")
    assert not errors, "\n".join(errors)


def test_fair_spread() -> None:
    v = _CommonVars()
    errors: list[str] = []
    for length in _LENGTHS:
        for rate in (0.04, 0.05, 0.06, 0.07):
            swap = v.make_swap(length, rate, 0.0)
            swap = v.make_swap(length, rate, swap.fair_spread())
            if abs(swap.npv()) > 1.0e-10:
                errors.append(f"{length} years, rate {rate}: value {swap.npv()} with the fair spread")
    assert not errors, "\n".join(errors)


def test_rate_dependency() -> None:
    v = _CommonVars()
    errors: list[str] = []
    for length in _LENGTHS:
        for spread in (-0.001, -0.01, 0.0, 0.01, 0.001):
            values = [v.make_swap(length, rate, spread).npv() for rate in (0.03, 0.04, 0.05, 0.06, 0.07)]
            if any(a < b for a, b in pairwise(values)):
                errors.append(f"{length} years, spread {spread}: the value rises with the fixed rate: {values}")
    assert not errors, "\n".join(errors)


def test_spread_dependency() -> None:
    v = _CommonVars()
    spreads = (-0.01, -0.002, -0.001, 0.0, 0.001, 0.002, 0.01)
    errors: list[str] = []
    for length in _LENGTHS:
        for rate in (0.04, 0.05, 0.06, 0.07):
            values = [v.make_swap(length, rate, spread).npv() for spread in spreads]
            if any(a > b for a, b in pairwise(values)):
                errors.append(f"{length} years, rate {rate}: the value falls with the spread: {values}")
    assert not errors, "\n".join(errors)


def test_in_arrears() -> None:
    """See Hull, 4th ed., page 550.

    Note: the calculation in the book is wrong (work out the adjustment and you'll get 0.05 + 0.000115 T1).
    """
    v = _CommonVars()
    following = BusinessDayConvention.Following
    calendar = NullCalendar()
    schedule = Schedule.from_rule(
        v.today,
        v.today + Period(5, _Y),
        Period.from_frequency(Frequency.Annual),
        calendar,
        following,
        following,
        DateGeneration.Forward,
        False,
    )
    day_counter = SimpleDayCounter()
    nominals = [100000000.0]
    one_year = 0.05
    curve = flat_rate(math.log(1.0 + one_year), day_counter, v.today)
    index = IborIndex(
        "dummy", Period(1, _Y), 0, EURCurrency(), calendar, following, False, day_counter, curve
    )

    fixed_leg = (
        FixedRateLeg(schedule).with_notionals(nominals).with_coupon_rates([one_year], day_counter).build()
    )

    volatility = ConstantOptionletVolatility(
        reference_date=v.today,
        calendar=NullCalendar(),
        business_day_convention=following,
        volatility=0.22,
        day_counter=day_counter,
    )
    floating_leg = (
        IborLeg(schedule, index)
        .with_notionals(nominals)
        .with_payment_day_counter(day_counter)
        .with_fixing_days(0)
        .with_gearings([])
        .with_spreads([])
        .in_arrears()
        .build()
    )
    set_coupon_pricer(floating_leg, BlackIborCouponPricer(volatility))

    swap = Swap.from_legs(floating_leg, fixed_leg)
    swap.set_pricing_engine(DiscountingSwapEngine(curve))
    assert abs(swap.npv() - -144813.0) <= 1.0


@pytest.mark.parametrize("using_at_par_coupons", [True, False])
def test_cached_value(using_at_par_coupons: bool) -> None:
    """C++ checks the value for the setting that the suite runs with."""
    if using_at_par_coupons:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    v = _CommonVars()
    v.today = Date.from_ymd(17, Month.June, 2002)
    ObservableSettings().evaluation_date = v.today
    v.settlement = v.calendar.advance(v.today, v.settlement_days, _D)
    v.link_to(flat_rate(0.05, Actual365Fixed(), v.settlement))

    swap = v.make_swap(10, 0.06, 0.001)
    assert swap.number_of_legs() == 2
    cached_npv = -5.872863313209 if using_at_par_coupons else -5.872342992212
    assert abs(swap.npv() - cached_npv) <= 1.0e-11


def test_third_wednesday_adjustment() -> None:
    v = _CommonVars()
    swap = v.make_swap(1, 0.0, -0.001, DateGeneration.ThirdWednesdayInclusive)
    assert swap.floating_schedule().start_date == Date.from_ymd(16, Month.September, 2015)
    assert swap.floating_schedule().end_date == Date.from_ymd(21, Month.September, 2016)


def test_notifications() -> None:
    v = _CommonVars()
    spot = v.calendar.advance(v.today, 2, _D)
    schedule = (
        MakeSchedule()
        .from_date(spot)
        .to(v.calendar.advance(spot, 2, _Y))
        .with_calendar(v.calendar)
        .with_frequency(Frequency.Semiannual)
        .build()
    )
    # C++ links the forecast handle to another curve; here the curve itself moves.
    forecast_rate = SimpleQuote(0.02)
    index = Euribor6M(flat_rate(forecast_rate, Actual365Fixed()))
    swap = VanillaSwap(
        SwapType.Payer,
        100000.0,
        schedule,
        0.03,
        Actual365Fixed(),
        schedule,
        index,
        0.0,
        Actual365Fixed(),
    )
    swap.set_pricing_engine(DiscountingSwapEngine(flat_rate(0.02, Actual365Fixed())))
    swap.npv()

    flag = Flag()
    swap.register_with(flag)
    flag.lower()

    forecast_rate.set_value(0.03)
    assert flag.is_up(), "swap was not notified of curve change"


def test_fixed_tenor_inference_with_termination_date() -> None:
    today = Date.from_ymd(15, Month.January, 2026)
    ObservableSettings().evaluation_date = today
    curve = flat_rate(0.03, Actual365Fixed())
    gbp_index = GBPLibor(Period(6, _M), curve)
    aud_index = Bbsw(Period(6, _M), curve)
    start_date = Date.from_ymd(19, Month.January, 2026)

    def fixed_periods(make: MakeVanillaSwap) -> int:
        return len(make.build().fixed_schedule()) - 1

    errors: list[str] = []
    for index, tenor, expected in (
        (gbp_index, Period(10, _Y), 20),  # semiannual
        (gbp_index, Period(6, _M), 1),  # annual
        (aud_index, Period(5, _Y), 10),  # semiannual
        (aud_index, Period(2, _Y), 8),  # quarterly
        (aud_index, Period(4, _Y), 8),  # semiannual, on the boundary
        (aud_index, Period(3, _Y), 12),  # quarterly
    ):
        obtained = fixed_periods(
            MakeVanillaSwap(tenor, index)
            .with_fixed_rate(0.03)
            .with_effective_date(start_date)
            .with_termination_date(start_date + tenor)
        )
        if obtained != expected:
            errors.append(f"{index.name()} {tenor}: {obtained} fixed periods, expected {expected}")
    assert not errors, "\n".join(errors)

    # without with_effective_date (settlement-derived start date)
    end_date_settlement = today + Period(10, _Y)
    make = MakeVanillaSwap(Period(10, _Y), gbp_index).with_fixed_rate(0.03)
    assert fixed_periods(make.with_termination_date(end_date_settlement)) == 20

    # with_termination_date clears the constructor tenor, so the date-based inference should use the
    # 10Y span, not the 6M arg
    end_date_10y = start_date + Period(10, _Y)
    make = MakeVanillaSwap(Period(6, _M), gbp_index).with_fixed_rate(0.03).with_effective_date(start_date)
    assert fixed_periods(make.with_termination_date(end_date_10y)) == 20

    # Explicit with_fixed_leg_tenor should always take precedence
    make = MakeVanillaSwap(Period(10, _Y), gbp_index).with_fixed_rate(0.03).with_effective_date(start_date)
    make = make.with_termination_date(end_date_10y).with_fixed_leg_tenor(Period(3, _M))
    assert fixed_periods(make) == 40


def test_settlement_days_effective_date_conflict() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.January, 2026)
    index = Euribor6M(flat_rate(0.03, Actual365Fixed()))
    effective_date = Date.from_ymd(19, Month.January, 2026)

    def make() -> MakeVanillaSwap:
        return MakeVanillaSwap(Period(5, _Y), index).with_fixed_rate(0.03)

    with pytest.raises(LibraryException, match="cannot set both"):
        make().with_settlement_days(2).with_effective_date(effective_date).build()
    with pytest.raises(LibraryException, match="cannot set both"):
        make().with_effective_date(effective_date).with_settlement_days(2).build()

    assert make().with_settlement_days(2).build().start_date() != Date()
    assert make().with_effective_date(effective_date).build().start_date() == effective_date
    assert make().build().start_date() != Date()


def test_spot_date_uses_fixing_calendar() -> None:
    """Regression test for issue #2546.

    When the index fixing calendar and the float/payment calendar disagree (a non-deliverable IRS with a local
    fixing calendar and a joint payment calendar), the spot date used to be pre-adjusted on the payment calendar but
    then advanced by valueDate on the fixing calendar, producing a start date one business day late.
    """
    fixing_calendar = Taiwan()
    payment_calendar = JointCalendar([Taiwan(), UnitedStates(UnitedStates.Market.FederalReserve)])
    index = IborIndex(
        "Taibor3M",
        Period(3, _M),
        2,
        TWDCurrency(),
        fixing_calendar,
        BusinessDayConvention.ModifiedFollowing,
        True,
        Actual365Fixed(),
        flat_rate(0.03, Actual365Fixed()),
    )

    # 19 January 2026 is the third Monday of January (Martin Luther King's birthday): a US Federal Reserve
    # holiday but a Taiwan business day, so the fixing calendar and the joint payment calendar diverge here.
    today = Date.from_ymd(19, Month.January, 2026)
    ObservableSettings().evaluation_date = today

    # The correct spot date is defined entirely by the index, i.e. the eval date adjusted and advanced on the
    # fixing calendar.
    expected_start = index.value_date(fixing_calendar.adjust(today))
    swap = (
        MakeVanillaSwap(Period(1, _Y), index)
        .with_fixed_rate(0.03)
        .with_fixed_leg_tenor(Period(1, _Y))
        .with_fixed_leg_day_count(Actual365Fixed())
        .with_floating_leg_calendar(payment_calendar)
        .with_fixed_leg_calendar(payment_calendar)
        .build()
    )
    assert swap.start_date() == expected_start

    # Sanity check: the buggy path pre-adjusted on the joint calendar, which would have rolled 19 January forward
    # to 20 January before the 2-day fixing advance, landing one business day late.
    assert index.value_date(payment_calendar.adjust(today)) != expected_start
