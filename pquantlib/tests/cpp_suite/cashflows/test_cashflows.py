"""When cash flows are included, default dates, ex-coupon dates, reference periods and what an Ibor coupon has fixed.

# C++ parity: test-suite/cashflows.cpp (v1.44.1).

The cases of coupons on several indices are in ``tests/cashflows/test_stub_ibor_coupon.py``.
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon, FixedRateLeg
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor3M
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate
from ._tools import (
    APR,
    AUG,
    DEC,
    FEB,
    JAN,
    MAR,
    SEP,
    Checks,
    date,
    days,
    evaluation_date,
    months,
    set_evaluation_date,
    years,
)

_ISMA = ActualActual(Convention.ISMA)


def _coupon(flow: CashFlow) -> Coupon:
    assert isinstance(flow, Coupon)
    return flow


@pytest.mark.parametrize(
    ("reference_date_events", "todays_cash_flows", "today_included", "reference_date_included"),
    [
        (False, None, False, False),
        (False, False, False, False),
        (True, None, True, True),
        (True, True, True, True),
        (True, False, False, True),
    ],
)
def test_settings(
    reference_date_events: bool,
    todays_cash_flows: bool | None,
    today_included: bool,
    reference_date_included: bool,
) -> None:
    """Whether flows at T+0, T+1 and T+2 are included at some days, by two settings."""
    today = evaluation_date()
    leg = [SimpleCashFlow(1.0, today + i) for i in range(3)]
    settings = ObservableSettings()
    settings.include_reference_date_events = reference_date_events
    settings.include_todays_cash_flows = todays_cash_flows

    checks = Checks()
    for n, day, expected in (
        (0, 0, today_included),
        (0, 1, False),
        (1, 0, True),
        (1, 1, reference_date_included),
        (1, 2, False),
        (2, 1, True),
        (2, 2, reference_date_included),
        (2, 3, False),
    ):
        checks.equal(not leg[n].has_occurred(today + day), expected, f"flow at T+{n} included at T+{day}:")

    # no discount to make calculations easier; C++ checks this with events at the reference date included
    settings.include_reference_date_events = True
    no_discount = InterestRate(0.0, Actual365Fixed(), Compounding.Continuous, Frequency.Annual)
    for todays, include_reference_date, expected in (
        (None, False, 2.0),
        (None, True, 3.0),
        (False, False, 2.0),
        (False, True, 2.0),
    ):
        settings.include_todays_cash_flows = todays
        npv = CashFlows.npv_yield(leg, no_discount, include_reference_date, today)
        checks.close(npv, expected, 1e-6, "NPV with today's flows", todays, "reference date", include_reference_date)
    checks.done()


def test_access_violation() -> None:
    """The Black pricer refuses a coupon that is not an Ibor coupon."""
    set_evaluation_date(date(7, APR, 2010))
    curve = flat_rate(0.04875825, Actual365Fixed(), date(9, APR, 2010))
    volatility = ConstantOptionletVolatility(
        settlement_days=2,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        volatility=0.10,
        day_counter=Actual365Fixed(),
    )
    index = USDLibor(months(3), curve)
    pay_date, start, end = date(20, DEC, 2013), date(20, SEP, 2013), date(20, DEC, 2013)
    coupon = FloatingRateCoupon(pay_date, 100, start, end, 2, index, 1.0, 0.0115 / 100)
    coupon.set_pricer(BlackIborCouponPricer(volatility))
    with pytest.raises(LibraryException, match="expected IborCoupon"):
        coupon.amount()


def _around_today(convention: BusinessDayConvention) -> Schedule:
    today = evaluation_date()
    return (
        MakeSchedule()
        .from_date(today - months(2))
        .to(today + months(4))
        .with_frequency(Frequency.Semiannual)
        .with_calendar(TARGET())
        .with_convention(convention)
        .backwards()
        .build()
    )


def test_default_settlement_date() -> None:
    leg = (
        FixedRateLeg(_around_today(BusinessDayConvention.Unadjusted))
        .with_notionals(100.0)
        .with_coupon_rates(0.03, Actual360())
        .with_payment_calendar(TARGET())
        .with_payment_adjustment(BusinessDayConvention.Following)
        .build()
    )
    assert CashFlows.accrued_period(leg, False) != 0.0
    assert CashFlows.accrued_days(leg, False) != 0
    assert CashFlows.accrued_amount(leg, False) != 0.0


def test_null_fixing_days() -> None:
    index = USDLibor(months(6))
    leg = (
        IborLeg(_around_today(BusinessDayConvention.Following), index)
        .with_notionals(100.0)
        .with_fixing_days(None)
        .build()
    )
    for flow in leg:
        assert isinstance(flow, IborCoupon)
        assert flow.fixing_days() == index.fixing_days()


def test_ex_coupon_dates() -> None:
    today = evaluation_date()
    schedule = (
        MakeSchedule()
        .from_date(today)
        .to(today + years(5))
        .with_frequency(Frequency.Monthly)
        .with_calendar(TARGET())
        .with_convention(BusinessDayConvention.Following)
        .build()
    )
    index = Euribor3M()

    def fixed() -> FixedRateLeg:
        return FixedRateLeg(schedule).with_notionals(100.0).with_coupon_rates(0.03, Actual360())

    def ibor() -> IborLeg:
        return IborLeg(schedule, index).with_notionals(100.0)

    calendar_days = (days(2), NullCalendar(), BusinessDayConvention.Unadjusted, False)
    business_days = (days(2), TARGET(), BusinessDayConvention.Preceding, False)
    checks = Checks()
    for name, leg in (("fixed", fixed().build()), ("floating", ibor().build())):
        for flow in leg:
            checks.equal(_coupon(flow).ex_coupon_date(), Date(), name, "ex-coupon date without a period")
    for name, leg in (
        ("fixed", fixed().with_ex_coupon_period(*calendar_days).build()),
        ("floating", ibor().with_ex_coupon_period(*calendar_days).build()),
    ):
        for flow in leg:
            coupon = _coupon(flow)
            checks.equal(coupon.ex_coupon_date(), coupon.accrual_end_date() - 2, name, "calendar days")
    for name, leg in (
        ("fixed", fixed().with_ex_coupon_period(*business_days).build()),
        ("floating", ibor().with_ex_coupon_period(*business_days).build()),
    ):
        for flow in leg:
            coupon = _coupon(flow)
            expected = TARGET().advance(coupon.accrual_end_date(), -2, TimeUnit.Days)
            checks.equal(coupon.ex_coupon_date(), expected, name, "business days")
    checks.done()


# --- reference periods of irregular coupons ------------------------------------


def test_irregular_first_coupon_reference_dates_at_end_of_month() -> None:
    schedule = (
        MakeSchedule()
        .from_date(date(17, JAN, 2017))
        .to(date(28, FEB, 2018))
        .with_frequency(Frequency.Semiannual)
        .with_convention(BusinessDayConvention.Unadjusted)
        .with_end_of_month()
        .backwards()
        .build()
    )
    leg = FixedRateLeg(schedule).with_notionals(100.0).with_coupon_rates(0.01, Actual360()).build()
    assert _coupon(leg[0]).reference_period_start() == date(31, AUG, 2016)


def test_irregular_first_coupon_reference_dates_at_end_of_calendar_month() -> None:
    schedule = (
        MakeSchedule()
        .with_calendar(UnitedStates(UnitedStates.Market.GovernmentBond))
        .from_date(date(30, SEP, 2017))
        .to(date(30, SEP, 2022))
        .with_tenor(months(6))
        .with_convention(BusinessDayConvention.Unadjusted)
        .with_termination_date_convention(BusinessDayConvention.Unadjusted)
        .with_first_date(date(31, MAR, 2018))
        .with_next_to_last_date(date(31, MAR, 2022))
        .with_end_of_month()
        .backwards()
        .build()
    )
    leg = FixedRateLeg(schedule).with_notionals(100.0).with_coupon_rates(0.01875, _ISMA).build()
    first = _coupon(leg[0])
    assert first.reference_period_start() == date(30, SEP, 2017)
    assert abs(first.amount() - 0.9375) <= 0.0001 * min(first.amount(), 0.9375)


def test_irregular_last_coupon_reference_dates_at_end_of_month() -> None:
    schedule = (
        MakeSchedule()
        .from_date(date(17, JAN, 2017))
        .to(date(15, SEP, 2018))
        .with_next_to_last_date(date(28, FEB, 2018))
        .with_frequency(Frequency.Semiannual)
        .with_convention(BusinessDayConvention.Unadjusted)
        .with_end_of_month()
        .backwards()
        .build()
    )
    leg = FixedRateLeg(schedule).with_notionals(100.0).with_coupon_rates(0.01, Actual360()).build()
    assert _coupon(leg[-1]).reference_period_end() == date(31, AUG, 2018)


def test_partial_schedule_leg_construction() -> None:
    """The first and the last period are irregular. Dates without metadata give no reference period of 6 months: it
    is that of the schedule then."""
    schedule = (
        MakeSchedule()
        .from_date(date(15, SEP, 2017))
        .to(date(30, SEP, 2020))
        .with_next_to_last_date(date(25, SEP, 2020))
        .with_frequency(Frequency.Semiannual)
        .backwards()
        .build()
    )
    with_metadata = Schedule(
        schedule.dates,
        calendar=NullCalendar(),
        convention=BusinessDayConvention.Unadjusted,
        termination_date_convention=BusinessDayConvention.Unadjusted,
        tenor=months(6),
        end_of_month=schedule.end_of_month,
        is_regular=schedule.is_regular,
    )
    without_metadata = Schedule(schedule.dates)

    regular = (date(25, MAR, 2017), date(25, SEP, 2017), date(25, SEP, 2020), date(25, MAR, 2021))
    irregular = (date(15, SEP, 2017), date(25, SEP, 2017), date(25, SEP, 2020), date(30, SEP, 2020))
    index = USDLibor(months(3))
    checks = Checks()
    for name, dates, expected in (
        ("rule", schedule, regular),
        ("dates with metadata", with_metadata, regular),
        ("dates only", without_metadata, irregular),
    ):
        fixed = FixedRateLeg(dates).with_notionals(100.0).with_coupon_rates(0.01, _ISMA).build()
        floating = IborLeg(dates, index).with_notionals(100.0).with_payment_day_counter(_ISMA).build()
        for leg, kind in ((fixed, FixedRateCoupon), (floating, FloatingRateCoupon)):
            first, last = leg[0], leg[-1]
            assert isinstance(first, kind)
            assert isinstance(last, kind)
            periods = (
                first.reference_period_start(),
                first.reference_period_end(),
                last.reference_period_start(),
                last.reference_period_end(),
            )
            checks.that(periods == expected, name, kind.__name__, *periods)
    checks.done()


# --- fixings of Ibor coupons ---------------------------------------------------


def _coupon_for_fixing_date(index: IborIndex, fixing_date: Date) -> IborCoupon:
    start, end = index.value_date(fixing_date), index.maturity_date(fixing_date)
    coupon = IborCoupon(end, 100.0, start, end, index.fixing_days(), index)
    coupon.set_pricer(BlackIborCouponPricer())
    return coupon


def test_fixed_ibor_coupon_without_forecast_curve() -> None:
    index = USDLibor(months(6))
    fixing_date = index.fixing_calendar().advance(evaluation_date(), -2, TimeUnit.Months)
    past_fixing = 0.01
    index.add_fixing(fixing_date, past_fixing)
    coupon = _coupon_for_fixing_date(index, fixing_date)
    expected = past_fixing * coupon.nominal() * coupon.accrual_period()
    assert abs(coupon.amount() - expected) <= 1e-8


def test_ibor_coupon_knows_whenit_has_fixed() -> None:
    today = evaluation_date()
    index = Euribor3M()
    calendar = index.fixing_calendar()
    settings = ObservableSettings()

    # a missing fixing in the past is an error for the rate only
    coupon = _coupon_for_fixing_date(index, calendar.advance(today, -1, TimeUnit.Days))
    index.clear_fixings()
    assert coupon.has_fixed()
    with pytest.raises(LibraryException):
        coupon.rate()

    coupon = _coupon_for_fixing_date(index, today)
    settings.enforces_todays_historic_fixings = False
    index.clear_fixings()
    assert not coupon.has_fixed()

    coupon = _coupon_for_fixing_date(index, today)
    settings.enforces_todays_historic_fixings = False
    index.add_fixing(coupon.fixing_date(), 0.01)
    assert coupon.has_fixed()

    coupon = _coupon_for_fixing_date(index, today)
    settings.enforces_todays_historic_fixings = True
    index.clear_fixings()
    assert coupon.has_fixed()
    with pytest.raises(LibraryException):
        coupon.rate()

    coupon = _coupon_for_fixing_date(index, calendar.advance(today, 1, TimeUnit.Days))
    assert not coupon.has_fixed()
