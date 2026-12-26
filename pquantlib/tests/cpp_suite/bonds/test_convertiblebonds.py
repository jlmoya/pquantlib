"""Convertible bonds against plain bonds and options, and a tree whose values grow beyond all bounds.

# C++ parity: test-suite/convertiblebonds.cpp (v1.44.1). ``testDividendsSpanningSettlementDate`` is in
# tests/pricingengines/bond/test_binomial_convertible_engine.py.
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor1Y
from pquantlib.instruments.bonds.convertible_bonds import (
    ConvertibleFixedCouponBond,
    ConvertibleFloatingRateBond,
    ConvertibleZeroCouponBond,
)
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.lattices.binomial_tree import CoxRossRubinstein
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.bond.binomial_convertible_engine import BinomialConvertibleEngine
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.processes.black_process import BlackProcess
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.forward_curve import ForwardCurve
from pquantlib.termstructures.yield_.forward_spreaded_term_structure import ForwardSpreadedTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, RelinkableQuote, date, set_evaluation_date
from tests.cpp_suite.utilities import flat_rate, flat_vol


class _CommonVars:
    def __init__(self) -> None:
        self.calendar = TARGET()
        today = ObservableSettings().evaluation_date_or_today()
        self.day_counter = Actual360()
        self.settlement_days = 3
        issue_date = self.calendar.advance(today, 2, TimeUnit.Days)
        self.maturity_date = self.calendar.advance(issue_date, 10, TimeUnit.Years)
        # reset to avoid inconsistencies as the schedule is backwards
        self.issue_date = self.calendar.advance(self.maturity_date, -10, TimeUnit.Years)
        self.fixing_days = self.calendar.business_days_between(today, self.issue_date)

        self.risk_free_rate = flat_rate(0.05, self.day_counter, today)
        self.process = BlackScholesMertonProcess(
            x0=SimpleQuote(50.0),
            dividend_ts=flat_rate(0.02, self.day_counter, today),
            risk_free_ts=self.risk_free_rate,
            black_vol_ts=flat_vol(0.15, self.day_counter, today),
        )
        self.credit_spread = RelinkableQuote(SimpleQuote(0.005))
        self.face_amount = 100.0
        self.redemption = 100.0
        self.conversion_ratio = self.redemption / 50.0

    def schedule(self, frequency: Frequency) -> Schedule:
        return (
            MakeSchedule()
            .from_date(self.issue_date)
            .to(self.maturity_date)
            .with_frequency(frequency)
            .with_calendar(self.calendar)
            .backwards()
            .build()
        )

    def engine(self, time_steps: int) -> BinomialConvertibleEngine:
        return BinomialConvertibleEngine(CoxRossRubinstein, self.process, time_steps, self.credit_spread)


def test_bond() -> None:
    """Deeply out of the money, a convertible bond is worth the plain bond under it."""
    v = _CommonVars()
    conversion_ratio = 1.0e-16
    exercises = {
        "European": EuropeanExercise(v.maturity_date),
        "American": AmericanExercise(v.issue_date, v.maturity_date),
    }
    engine = v.engine(1001)
    discount_curve = ForwardSpreadedTermStructure(v.risk_free_rate, v.credit_spread)
    bond_engine = DiscountingBondEngine(discount_curve)

    with Checks() as checks:
        zero = ZeroCouponBond(
            v.settlement_days,
            v.calendar,
            100.0,
            v.maturity_date,
            BusinessDayConvention.Following,
            v.redemption,
            v.issue_date,
        )
        zero.set_pricing_engine(bond_engine)
        for name, exercise in exercises.items():
            convertible_zero = ConvertibleZeroCouponBond(
                exercise,
                conversion_ratio,
                [],
                v.issue_date,
                v.settlement_days,
                v.day_counter,
                v.schedule(Frequency.Once),
                v.redemption,
            )
            convertible_zero.set_pricing_engine(engine)
            checks.close(
                convertible_zero.npv(),
                zero.settlement_value(),
                1.0e-2 * (v.face_amount / 100.0),
                name,
                "zero",
            )

        coupons = [0.05]
        schedule = v.schedule(Frequency.Annual)
        fixed = FixedRateBond(
            v.settlement_days,
            v.face_amount,
            schedule,
            coupons,
            v.day_counter,
            BusinessDayConvention.Following,
            v.redemption,
            v.issue_date,
        )
        fixed.set_pricing_engine(bond_engine)
        for name, exercise in exercises.items():
            convertible_fixed = ConvertibleFixedCouponBond(
                exercise,
                conversion_ratio,
                [],
                v.issue_date,
                v.settlement_days,
                coupons,
                v.day_counter,
                schedule,
                v.redemption,
            )
            convertible_fixed.set_pricing_engine(engine)
            checks.close(
                convertible_fixed.npv(),
                fixed.settlement_value(),
                2.0e-2 * (v.face_amount / 100.0),
                name,
                "fixed",
            )

        index = Euribor1Y(discount_curve)
        float_schedule = Schedule.from_rule(
            v.issue_date,
            v.maturity_date,
            Period.from_frequency(Frequency.Annual),
            v.calendar,
            BusinessDayConvention.Following,
            BusinessDayConvention.Following,
            DateGeneration.Backward,
            False,
        )
        floating = FloatingRateBond(
            v.settlement_days,
            v.face_amount,
            float_schedule,
            index,
            v.day_counter,
            BusinessDayConvention.Following,
            v.fixing_days,
            [1.0],
            (),
            None,
            None,
            False,
            v.redemption,
            v.issue_date,
        )
        floating.set_pricing_engine(bond_engine)
        set_coupon_pricer(floating.cashflows(), BlackIborCouponPricer())
        for name, exercise in exercises.items():
            convertible_floating = ConvertibleFloatingRateBond(
                exercise,
                conversion_ratio,
                [],
                v.issue_date,
                v.settlement_days,
                index,
                v.fixing_days,
                [],
                v.day_counter,
                schedule,
                v.redemption,
            )
            convertible_floating.set_pricing_engine(engine)
            checks.close(
                convertible_floating.npv(),
                floating.settlement_value(),
                2.0e-2 * (v.face_amount / 100.0),
                name,
                "floating",
            )


def test_option() -> None:
    """Without a credit spread, a convertible zero-coupon bond is a zero-coupon bond and a call."""
    v = _CommonVars()
    exercise = EuropeanExercise(v.maturity_date)
    time_steps = 2001
    engine = v.engine(time_steps)
    v.credit_spread.link_to(SimpleQuote(0.0))

    zero = ConvertibleZeroCouponBond(
        exercise,
        v.conversion_ratio,
        [],
        v.issue_date,
        0,
        v.day_counter,
        v.schedule(Frequency.Once),
        v.redemption,
    )
    zero.set_pricing_engine(engine)

    option = VanillaOption(PlainVanillaPayoff(OptionType.Call, v.redemption / v.conversion_ratio), exercise)
    option.set_pricing_engine(BinomialVanillaEngine(v.process, time_steps, TreeBuilder.CoxRossRubinstein))

    expected = (v.face_amount / 100.0) * (
        v.redemption * v.risk_free_rate.discount(v.maturity_date) + v.conversion_ratio * option.npv()
    )
    with Checks() as checks:
        checks.close(zero.npv(), expected, 5.0e-2 * (v.face_amount / 100.0), "convertible zero")


def test_regression() -> None:
    """The volatility of 2169% makes the tree overflow, and the engine must refuse the result."""
    today = date(23, Month.December, 2008)
    tomorrow = today + 1
    set_evaluation_date(tomorrow)

    forwards = {
        date(29, Month.December, 2008): 0.0025999342800,
        date(5, Month.January, 2009): 0.0025999342800,
        date(29, Month.January, 2009): 0.0053123275500,
        date(27, Month.February, 2009): 0.0197049598721,
        date(30, Month.March, 2009): 0.0220524845296,
        date(29, Month.June, 2009): 0.0217076395643,
        date(29, Month.December, 2009): 0.0230349627478,
        date(29, Month.December, 2010): 0.0087631647476,
        date(29, Month.December, 2011): 0.0219084299499,
        date(31, Month.December, 2012): 0.0244798766219,
        date(30, Month.December, 2013): 0.0267885498456,
        date(29, Month.December, 2014): 0.0266922867562,
        date(29, Month.December, 2015): 0.0271052126386,
        date(29, Month.December, 2016): 0.0268829891648,
        date(29, Month.December, 2017): 0.0264594744498,
        date(31, Month.December, 2018): 0.0273450367424,
        date(30, Month.December, 2019): 0.0294852614749,
        date(29, Month.December, 2020): 0.0285556119719,
        date(29, Month.December, 2021): 0.0305557764659,
        date(29, Month.December, 2022): 0.0292244738422,
        date(29, Month.December, 2023): 0.0263917004194,
        date(29, Month.December, 2028): 0.0239626970243,
        date(29, Month.December, 2033): 0.0216417108090,
        date(29, Month.December, 2038): 0.0228343838422,
        date(31, Month.December, 2199): 0.0228343838422,
    }
    day_counter = Thirty360(Convention.BondBasis)
    process = BlackProcess(
        x0=SimpleQuote(2.9084382818797443),
        risk_free_ts=ForwardCurve(list(forwards), list(forwards.values()), Actual360()),
        black_vol_ts=BlackConstantVol(
            reference_date=tomorrow,
            calendar=NullCalendar(),
            volatility=21.685235548092248,
            day_counter=day_counter,
        ),
    )

    issue_date = date(23, Month.July, 2008)
    maturity_date = date(1, Month.August, 2013)
    schedule = (
        MakeSchedule()
        .from_date(issue_date)
        .to(maturity_date)
        .with_tenor(Period(6, TimeUnit.Months))
        .with_calendar(UnitedStates(UnitedStates.Market.GovernmentBond))
        .with_convention(BusinessDayConvention.Unadjusted)
        .build()
    )
    bond = ConvertibleFixedCouponBond(
        EuropeanExercise(maturity_date),
        100.0 / 20.3175,
        [],
        issue_date,
        3,
        [0.05] * (len(schedule) - 1),
        day_counter,
        schedule,
        100.0,
    )
    bond.set_pricing_engine(
        BinomialConvertibleEngine(CoxRossRubinstein, process, 600, SimpleQuote(0.11498700678012874), [])
    )
    with pytest.raises(LibraryException, match="floating-point overflow on tree grid"):
        bond.npv()
