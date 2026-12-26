"""Prices, yields and spreads of bonds: consistency, and values of the market.

# C++ parity: test-suite/bonds.cpp (v1.44.1).

``testBasisPointValue`` and the cases on yields in the final and in a long first coupon period are in
tests/instruments/bonds/test_bond_yields_cpp.py.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import pytest

from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.duration import Duration
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.business_252 import Business252
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.indexes.ibor.aud_libor import AUDLibor
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.instruments.bond import Bond, BondPrice, BondPriceType
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.bond_functions import BondFunctions
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.bond.risky_bond_engine import RiskyBondEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.australia import Australia
from pquantlib.time.calendars.brazil import Brazil
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date, set_evaluation_date
from tests.cpp_suite.utilities import flat_rate

_FOLLOWING = BusinessDayConvention.Following
_MODIFIED_FOLLOWING = BusinessDayConvention.ModifiedFollowing
_UNADJUSTED = BusinessDayConvention.Unadjusted

_COMPOUNDED = Compounding.Compounded
_CONTINUOUS = Compounding.Continuous

_ANNUAL = Frequency.Annual
_SEMIANNUAL = Frequency.Semiannual

_FACE_AMOUNT = 1000000.0


def _isma(schedule: Schedule | None = None) -> ActualActual:
    return ActualActual(ActualActualConvention.ISMA, schedule)


def _government_bond() -> UnitedStates:
    return UnitedStates(UnitedStates.Market.GovernmentBond)


def _clean(amount: float) -> BondPrice:
    return BondPrice(amount, BondPriceType.Clean)


def _dirty(amount: float) -> BondPrice:
    return BondPrice(amount, BondPriceType.Dirty)


def _backward(
    start: Date,
    end: Date,
    calendar: Calendar,
    frequency: Frequency = _SEMIANNUAL,
    convention: BusinessDayConvention = _UNADJUSTED,
    end_of_month: bool = False,
) -> Schedule:
    return Schedule.from_rule(
        start,
        end,
        Period.from_frequency(frequency),
        calendar,
        convention,
        convention,
        DateGeneration.Backward,
        end_of_month,
    )


def _today() -> Date:
    """The date of the settings, where C++ takes ``Date::todaysDate()``."""
    today = TARGET().adjust(ObservableSettings().evaluation_date_or_today())
    set_evaluation_date(today)
    return today


def _consistency_bonds(
    today: Date, issue_months: tuple[int, ...], day_counter: DayCounter
) -> Iterator[tuple[str, FixedRateBond, float, Frequency]]:
    """The bonds of the cases on consistency, each with its description, its coupon and its frequency."""
    calendar = TARGET()
    for months, years, coupon, frequency in itertools.product(
        issue_months, (3, 5, 10, 15, 20), (0.02, 0.05, 0.08), (_SEMIANNUAL, _ANNUAL)
    ):
        issue = calendar.advance(today, months, TimeUnit.Months)
        maturity = calendar.advance(issue, years, TimeUnit.Years)
        bond = FixedRateBond(
            3,
            _FACE_AMOUNT,
            _backward(issue, maturity, calendar, frequency),
            [coupon],
            day_counter,
            _MODIFIED_FOLLOWING,
            100.0,
            issue,
        )
        yield f"{issue} to {maturity}, coupon {coupon}, {frequency}", bond, coupon, frequency


_ISSUE_MONTHS = (-24, -18, -12, -6, 0, 6, 12, 18, 24)


def test_yield() -> None:
    today = _today()
    day_counter = Thirty360(Thirty360Convention.BondBasis)
    tolerance, max_evaluations = 1.0e-7, 100

    failures: list[str] = []
    for name, bond, _, frequency in _consistency_bonds(today, _ISSUE_MONTHS, day_counter):
        for compounding, m in itertools.product((_COMPOUNDED, _CONTINUOUS), (0.03, 0.04, 0.05, 0.06, 0.07)):
            for price_from_rate, price_type in (
                (BondFunctions.clean_price_from_rate, BondPriceType.Clean),
                (BondFunctions.dirty_price_from_rate, BondPriceType.Dirty),
            ):
                price = price_from_rate(bond, m, day_counter, compounding, frequency)
                calculated = BondFunctions.bond_yield(
                    bond,
                    BondPrice(price, price_type),
                    day_counter,
                    compounding,
                    frequency,
                    None,
                    tolerance,
                    max_evaluations,
                    0.05,
                )
                if not abs(m - calculated) <= tolerance:
                    # the difference might not matter
                    price2 = price_from_rate(bond, calculated, day_counter, compounding, frequency)
                    if not abs(price - price2) / price <= tolerance:
                        failures.append(
                            f"{name}, {compounding}, {price_type}: yield {m}, price {price}, "
                            f"yield' {calculated}, price' {price2}"
                        )
    assert not failures, "\n".join(failures)


def test_atm_rate() -> None:
    today = _today()
    tolerance = 1.0e-7
    curve = flat_rate(0.03, Actual360(), today)
    engine = DiscountingBondEngine(curve)

    with Checks() as checks:
        for name, bond, coupon, _ in _consistency_bonds(
            today, _ISSUE_MONTHS, Thirty360(Thirty360Convention.BondBasis)
        ):
            bond.set_pricing_engine(engine)
            for price in (_clean(bond.clean_price()), _dirty(bond.dirty_price())):
                calculated = BondFunctions.atm_rate(bond, curve, bond.settlement_date(), price)
                checks.close(calculated, coupon, tolerance, f"{name}: atm rate from {price.type()}")


def test_zspread() -> None:
    today = _today()
    tolerance, max_evaluations = 1.0e-7, 100
    curve = flat_rate(0.03, Actual360(), today)

    failures: list[str] = []
    for name, bond, _, frequency in _consistency_bonds(
        today, _ISSUE_MONTHS, Thirty360(Thirty360Convention.BondBasis)
    ):
        for compounding, spread in itertools.product(
            (_COMPOUNDED, _CONTINUOUS), (-0.01, -0.005, 0.0, 0.005, 0.01)
        ):
            for price_from_spread, price_type in (
                (BondFunctions.clean_price_from_z_spread, BondPriceType.Clean),
                (BondFunctions.dirty_price_from_z_spread, BondPriceType.Dirty),
            ):
                price = price_from_spread(bond, curve, spread, compounding, frequency)
                calculated = BondFunctions.z_spread(
                    bond,
                    BondPrice(price, price_type),
                    curve,
                    compounding,
                    frequency,
                    None,
                    tolerance,
                    max_evaluations,
                )
                if not abs(spread - calculated) <= tolerance:
                    # the difference might not matter
                    price2 = price_from_spread(bond, curve, calculated, compounding, frequency)
                    if not abs(price - price2) / price <= tolerance:
                        failures.append(
                            f"{name}, {compounding}, {price_type}: spread {spread}, price {price}, "
                            f"spread' {calculated}, price' {price2}"
                        )
    assert not failures, "\n".join(failures)


def test_theoretical() -> None:
    today = _today()
    day_counter = Actual360()
    tolerance, max_evaluations = 1.0e-7, 100

    with Checks() as checks:
        for name, bond, _, frequency in _consistency_bonds(today, (0,), day_counter):
            rate = SimpleQuote(0.0)
            bond.set_pricing_engine(DiscountingBondEngine(flat_rate(rate, day_counter, today)))

            for m in (0.03, 0.04, 0.05, 0.06, 0.07):
                rate.set_value(m)

                price = BondFunctions.clean_price_from_rate(bond, m, day_counter, _CONTINUOUS, frequency)
                calculated_price = bond.clean_price()
                checks.close(calculated_price, price, tolerance, f"{name}, yield {m}: clean price")
                calculated_yield = BondFunctions.bond_yield(
                    bond,
                    _clean(calculated_price),
                    day_counter,
                    _CONTINUOUS,
                    frequency,
                    bond.settlement_date(),
                    tolerance,
                    max_evaluations,
                )
                checks.close(calculated_yield, m, tolerance, f"{name}: yield from clean price")

                price = BondFunctions.dirty_price_from_rate(bond, m, day_counter, _CONTINUOUS, frequency)
                calculated_price = bond.dirty_price()
                checks.close(calculated_price, price, tolerance, f"{name}, yield {m}: dirty price")
                calculated_yield = BondFunctions.bond_yield(
                    bond,
                    _dirty(calculated_price),
                    day_counter,
                    _CONTINUOUS,
                    frequency,
                    bond.settlement_date(),
                    tolerance,
                    max_evaluations,
                    0.05,
                )
                checks.close(calculated_yield, m, tolerance, f"{name}: yield from dirty price")


def test_cached() -> None:
    today = date(22, Month.November, 2004)
    set_evaluation_date(today)
    settlement_days = 1
    tolerance = 1.0e-6
    engine = DiscountingBondEngine(flat_rate(0.03, Actual360(), today))

    # With the end of the month the first coupon runs from 31 October, so that it is a whole one, as the day
    # counter without a schedule takes it to be.
    schedule1 = _backward(
        date(31, Month.October, 2004),
        date(31, Month.October, 2006),
        NullCalendar(),
        end_of_month=True,
    )
    schedule2 = _backward(date(15, Month.November, 2004), date(15, Month.November, 2009), NullCalendar())

    with Checks() as checks:
        # the market values are those of the evaluation date
        for number, schedule, coupon, issue, market_price, market_yield, prices, yields in (
            (
                1,
                schedule1,
                0.025,
                date(1, Month.November, 2004),
                99.203125,
                0.02925,
                (99.204505, 98.943393),
                (0.029257, 0.029045, 0.030423),
            ),
            (
                2,
                schedule2,
                0.035,
                date(15, Month.November, 2004),
                99.6875,
                0.03569,
                (99.687192, 101.986794),
                (0.035689, 0.035375, 0.030432),
            ),
        ):
            for with_schedule in (True, False):
                name = f"bond {number} {'with' if with_schedule else 'without'} schedule"
                dc = _isma(schedule if with_schedule else None)
                bond = FixedRateBond(
                    settlement_days, _FACE_AMOUNT, schedule, [coupon], dc, _MODIFIED_FOLLOWING, 100.0, issue
                )
                bond.set_pricing_engine(engine)

                checks.close(
                    BondFunctions.clean_price_from_rate(bond, market_yield, dc, _COMPOUNDED, _SEMIANNUAL),
                    prices[0],
                    tolerance,
                    f"{name}: price",
                )
                checks.close(bond.clean_price(), prices[1], tolerance, f"{name}: clean price")
                checks.close(
                    BondFunctions.bond_yield(bond, _clean(market_price), dc, _COMPOUNDED, _SEMIANNUAL),
                    yields[0],
                    tolerance,
                    f"{name}: compounded yield",
                )
                checks.close(
                    BondFunctions.bond_yield(bond, _clean(market_price), dc, _CONTINUOUS, _SEMIANNUAL),
                    yields[1],
                    tolerance,
                    f"{name}: continuous yield",
                )
                checks.close(
                    BondFunctions.bond_yield(
                        bond, _clean(bond.clean_price()), dc, _CONTINUOUS, _SEMIANNUAL, bond.settlement_date()
                    ),
                    yields[2],
                    tolerance,
                    f"{name}: continuous yield of the clean price",
                )

        # with explicit settlement date:

        schedule3 = _backward(
            date(30, Month.November, 2004), date(30, Month.November, 2006), _government_bond()
        )
        market_yield3, cached_price3 = 0.02997, 99.764759
        settlement_date = date(30, Month.November, 2004)
        bonds = [
            FixedRateBond(
                settlement_days,
                _FACE_AMOUNT,
                schedule3,
                [0.02875],
                dc,
                _MODIFIED_FOLLOWING,
                100.0,
                date(30, Month.November, 2004),
            )
            for dc in (_isma(schedule3), _isma())
        ]
        for bond in bonds:
            bond.set_pricing_engine(engine)
            price = BondFunctions.clean_price_from_rate(
                bond, market_yield3, bond.day_counter(), _COMPOUNDED, _SEMIANNUAL, settlement_date
            )
            checks.close(price, cached_price3, tolerance, "price of bond 3")

        # this should give the same result since the issue date is the earliest possible settlement date

        set_evaluation_date(date(22, Month.November, 2004))
        for bond in bonds:
            price = BondFunctions.clean_price_from_rate(
                bond, market_yield3, bond.day_counter(), _COMPOUNDED, _SEMIANNUAL
            )
            checks.close(price, cached_price3, tolerance, "price of bond 3 for the earliest settlement date")


def test_cached_zero() -> None:
    today = date(22, Month.November, 2004)
    set_evaluation_date(today)
    engine = DiscountingBondEngine(flat_rate(0.03, Actual360(), today))

    with Checks() as checks:
        for year, cached_price in ((2008, 88.551726), (2007, 91.278949), (2006, 94.098006)):
            bond = ZeroCouponBond(
                1,
                _government_bond(),
                _FACE_AMOUNT,
                date(30, Month.November, year),
                _MODIFIED_FOLLOWING,
                100.0,
                date(30, Month.November, 2004),
            )
            bond.set_pricing_engine(engine)
            checks.close(bond.clean_price(), cached_price, 1.0e-6, f"price of the bond to {year}")


_COUPON_RATES = (0.02875, 0.03, 0.03125, 0.0325)


def _stub_schedule() -> Schedule:
    return Schedule.from_rule(
        date(30, Month.November, 2004),
        date(30, Month.March, 2009),
        Period.from_frequency(_SEMIANNUAL),
        _government_bond(),
        _UNADJUSTED,
        _UNADJUSTED,
        DateGeneration.Backward,
        False,
        Date(),
        date(30, Month.November, 2008),
    )


def test_cached_fixed() -> None:
    today = date(22, Month.November, 2004)
    set_evaluation_date(today)
    engine = DiscountingBondEngine(flat_rate(0.03, Actual360(), today))
    start = date(30, Month.November, 2004)
    schedule = _backward(start, date(30, Month.November, 2008), _government_bond())

    with Checks() as checks:
        for name, sch, coupons, cached_price in (
            ("plain", schedule, (0.02875,), 99.298100),
            ("varying coupons", schedule, _COUPON_RATES, 100.334149),
            ("stub date", _stub_schedule(), _COUPON_RATES, 100.382794),
        ):
            bond = FixedRateBond(1, _FACE_AMOUNT, sch, coupons, _isma(), _MODIFIED_FOLLOWING, 100.0, start)
            bond.set_pricing_engine(engine)
            checks.close(bond.clean_price(), cached_price, 1.0e-6, name)


@pytest.mark.parametrize("at_par", [True, False])
def test_cached_floating(at_par: bool) -> None:
    if at_par:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    today = date(22, Month.November, 2004)
    set_evaluation_date(today)

    risk_free_rate = flat_rate(0.025, Actual360(), today)
    discount_curve = flat_rate(0.03, Actual360(), today)
    index = USDLibor(Period(6, TimeUnit.Months), risk_free_rate)
    pricer = BlackIborCouponPricer()
    start = date(30, Month.November, 2004)
    schedule = _backward(
        start, date(30, Month.November, 2008), _government_bond(), convention=_MODIFIED_FOLLOWING
    )
    schedule2 = _backward(
        date(26, Month.November, 2003),
        date(26, Month.November, 2007),
        _government_bond(),
        convention=_MODIFIED_FOLLOWING,
    )
    spreads = (0.001, 0.0012, 0.0014, 0.0016)
    index.add_fixing(date(25, Month.May, 2004), 0.0402)

    def bond(
        sch: Schedule, spreads: tuple[float, ...], issue: Date, ex_coupon_period: Period | None = None
    ) -> FloatingRateBond:
        return FloatingRateBond(
            1,
            _FACE_AMOUNT,
            sch,
            index,
            _isma(),
            _MODIFIED_FOLLOWING,
            1,
            (),
            spreads,
            None,
            None,
            False,
            100.0,
            issue,
            ex_coupon_period,
        )

    ex_coupon = Period(6, TimeUnit.Days)
    with Checks() as checks:
        for name, floater, curve, cached_price in (
            ("plain", bond(schedule, (), start), risk_free_rate, 99.874646 if at_par else 99.874645),
            ("different risk-free and discount curve", bond(schedule, (), start), discount_curve, 97.955904),
            (
                "varying spread",
                bond(schedule, spreads, start),
                discount_curve,
                98.495459 if at_par else 98.495458,
            ),
            (
                "ex-coupon period",
                bond(schedule2, spreads, date(29, Month.October, 2004), ex_coupon),
                discount_curve,
                98.892055 if at_par else 98.892346,
            ),
        ):
            floater.set_pricing_engine(DiscountingBondEngine(curve))
            set_coupon_pricer(floater.cashflows(), pricer)
            checks.close(floater.clean_price(), cached_price, 1.0e-6, name)


def test_brazilian_cached() -> None:
    """NTN-F bonds against the prices of Andima."""
    today = date(6, Month.June, 2007)
    set_evaluation_date(today)
    issue_date = date(1, Month.January, 2007)
    face_amount = 1000.0
    # The tolerance is high because Andima truncate yields
    tolerance = 1.0e-4

    coupon_rate = InterestRate(0.1, Thirty360(Thirty360Convention.BondBasis), _COMPOUNDED, _ANNUAL)
    with Checks() as checks:
        for maturity, market_yield, cached_price in (
            (date(1, Month.January, 2008), 0.114614, 1034.63031372),
            (date(1, Month.January, 2010), 0.105726, 1030.09919487),
            (date(1, Month.July, 2010), 0.105328, 1029.98307160),
            (date(1, Month.January, 2012), 0.104283, 1028.13585068),
            (date(1, Month.January, 2014), 0.103218, 1028.33383817),
            (date(1, Month.January, 2017), 0.102948, 1026.19716497),
        ):
            y = InterestRate(market_yield, Business252(Brazil()), _COMPOUNDED, _ANNUAL)
            schedule = _backward(issue_date, maturity, Brazil(Brazil.Market.Settlement))
            coupons = (
                FixedRateLeg(schedule)
                .with_notionals(face_amount)
                .with_coupon_rates([coupon_rate])
                .with_payment_adjustment(_FOLLOWING)
                .build()
            )
            bond = Bond(1, schedule.calendar, issue_date, coupons)
            clean_price = BondFunctions.clean_price_from_rate(
                bond, y.rate(), y.day_counter(), y.compounding(), y.frequency(), today
            )
            price = face_amount * (clean_price + bond.accrued_amount(today)) / 100.0
            checks.close(price, cached_price, tolerance, f"price of the bond to {maturity}")


def _check_ex_coupon_bond(
    bond: FixedRateBond,
    dc: DayCounter,
    cases: tuple[tuple[Date, float, float, float, float, float, float], ...],
    tolerances: tuple[float, float, float, float],
) -> None:
    """Each case: settlement date, price, accrued amount, NPV, yield, duration and convexity.

    The tolerances are those of the amounts, the yield, the duration and the convexity.
    """
    leg = bond.cashflows()
    amount_tolerance, yield_tolerance, duration_tolerance, convexity_tolerance = tolerances
    with Checks() as checks:
        for settlement, test_price, accrued_amount, npv, market_yield, duration, convexity in cases:
            accrued = bond.accrued_amount(settlement)
            checks.close(accrued, accrued_amount, amount_tolerance, f"accrued amount at {settlement}")

            value = test_price + accrued
            checks.close(value, npv, amount_tolerance, f"NPV at {settlement}")

            y = CashFlows.irr(leg, value, dc, _COMPOUNDED, _SEMIANNUAL, False, settlement)
            checks.close(y, market_yield, yield_tolerance, f"yield at {settlement}")

            rate = InterestRate(y, dc, _COMPOUNDED, _SEMIANNUAL)
            calculated = CashFlows.duration(leg, rate, Duration.Modified, False, settlement)
            checks.close(calculated, duration, duration_tolerance, f"duration at {settlement}")

            calculated = CashFlows.convexity(leg, rate, False, settlement)
            checks.close(calculated, convexity, convexity_tolerance, f"convexity at {settlement}")

            value = CashFlows.npv_yield(leg, rate, False, settlement)
            checks.close(value, npv, amount_tolerance, f"NPV from yield at {settlement}")
            checks.close(value - accrued, test_price, amount_tolerance, f"price from yield at {settlement}")


def _ex_coupon_schedule(start: Date, end: Date, first: Date) -> Schedule:
    return Schedule.from_rule(
        start,
        end,
        Period(6, TimeUnit.Months),
        NullCalendar(),
        _UNADJUSTED,
        _UNADJUSTED,
        DateGeneration.Forward,
        True,
        first,
    )


def test_ex_coupon_gilt() -> None:
    """The gilt GB0009997999 against values of Bloomberg.

    UK gilts have an ex-coupon date 7 business days before the coupon is due. On that date the bond still
    trades cum coupon, so 6 days of the UK calendar are used here.
    """
    calendar = UnitedKingdom()
    issue_date = date(29, Month.February, 1996)
    schedule = _ex_coupon_schedule(issue_date, date(7, Month.June, 2021), date(7, Month.June, 1996))
    dc = _isma(schedule)
    bond = FixedRateBond(
        3,
        100.0,
        schedule,
        [0.08],
        dc,
        _UNADJUSTED,
        100.0,
        issue_date,
        calendar,
        Period(6, TimeUnit.Days),
        calendar,
    )
    may = Month.May
    _check_ex_coupon_bond(
        bond,
        dc,
        (
            (date(29, may, 2013), 103.0, 3.8021978, 106.8021978, 0.0749518, 5.6760445, 42.1531486),
            (date(30, may, 2013), 103.0, -0.1758242, 102.8241758, 0.0749618, 5.8928163, 43.7562186),
            (date(31, may, 2013), 103.0, -0.1538462, 102.8461538, 0.0749599, 5.8901860, 43.7239438),
        ),
        (1e-6, 1e-6, 1e-6, 1e-6),
    )


def test_ex_coupon_australian_bond() -> None:
    """The bond AU300TB01208 against values of Bloomberg.

    Australian government bonds trade ex coupon from 7 calendar days before the coupon is due. Their accrued
    interest is rounded to 3 decimal places.
    """
    issue_date = date(10, Month.June, 2004)
    schedule = _ex_coupon_schedule(
        date(15, Month.February, 2004),
        date(15, Month.February, 2017),
        date(15, Month.August, 2004),
    )
    dc = _isma(schedule)
    bond = FixedRateBond(
        3,
        100.0,
        schedule,
        [0.06],
        dc,
        _UNADJUSTED,
        100.0,
        issue_date,
        Australia(),
        Period(7, TimeUnit.Days),
        NullCalendar(),
    )
    august = Month.August
    _check_ex_coupon_bond(
        bond,
        dc,
        (
            (date(7, august, 2014), 103.0, 2.8670, 105.867, 0.04723, 2.26276, 6.54870),
            (date(8, august, 2014), 103.0, -0.1160, 102.884, 0.047235, 2.32536, 6.72531),
            (date(11, august, 2014), 103.0, -0.0660, 102.934, 0.04719, 2.31732, 6.68407),
        ),
        (1e-3, 1e-5, 1e-5, 1e-4),
    )


def test_bond_from_schedule_with_date_vector() -> None:
    """The South African bond R2048, whose schedule needs dates of its own."""
    # When pricing bond from Yield To Maturity, use NullCalendar()
    calendar = NullCalendar()
    issue_date = date(29, Month.June, 2012)
    evaluation_date = calendar.adjust(date(7, Month.September, 2015))
    settlement_date = calendar.advance(evaluation_date, 3, TimeUnit.Days)
    set_evaluation_date(evaluation_date)

    # The coupons are paid on 31 August and at the end of February. To get the latter the maturity is a 29th,
    # but the bond pays on the 28th in leap years too.
    schedule = Schedule.from_rule(
        issue_date,
        date(29, Month.February, 2048),
        Period(6, TimeUnit.Months),
        NullCalendar(),
        _UNADJUSTED,
        _UNADJUSTED,
        DateGeneration.Backward,
        True,
    )
    schedule = Schedule(
        [
            date(28, Month.February, d.year())
            if d.month() == Month.February and d.day_of_month() == 29
            else d
            for d in schedule.dates
        ],
        calendar=schedule.calendar,
        convention=schedule.business_day_convention,
        termination_date_convention=schedule.termination_date_business_day_convention,
        tenor=schedule.tenor,
        rule=schedule.rule,
        end_of_month=schedule.end_of_month,
        is_regular=schedule.is_regular,
    )
    dc = ActualActual(ActualActualConvention.Bond, schedule)
    bond = FixedRateBond(
        0,
        100.0,
        schedule,
        [0.0875],
        dc,
        _FOLLOWING,
        100.0,
        issue_date,
        calendar,
        Period(10, TimeUnit.Days),
        calendar,
        _UNADJUSTED,
        False,
    )

    # Yield as quoted in market
    y = InterestRate(0.09185, dc, _COMPOUNDED, _SEMIANNUAL)
    calculated = BondFunctions.dirty_price_from_yield(bond, y, settlement_date)
    assert abs(calculated - 95.75706) <= 1e-5, calculated


def test_fixed_bond_with_given_dates() -> None:
    today = date(22, Month.November, 2004)
    set_evaluation_date(today)
    engine = DiscountingBondEngine(flat_rate(0.03, Actual360(), today))
    start = date(30, Month.November, 2004)
    schedule = _backward(start, date(30, Month.November, 2008), _government_bond())

    def price(sch: Schedule, coupons: tuple[float, ...], dc: DayCounter) -> float:
        bond = FixedRateBond(1, _FACE_AMOUNT, sch, coupons, dc, _MODIFIED_FOLLOWING, 100.0, start)
        bond.set_pricing_engine(engine)
        return bond.clean_price()

    def copy(sch: Schedule) -> Schedule:
        return Schedule(
            sch.dates,
            calendar=_government_bond(),
            convention=_UNADJUSTED,
            termination_date_convention=_UNADJUSTED,
            tenor=Period.from_frequency(_SEMIANNUAL),
            rule=DateGeneration.Backward,
            end_of_month=False,
            is_regular=[True] * (len(sch.dates) - 1),
        )

    with Checks() as checks:
        for name, sch, coupons, dc in (
            ("plain", schedule, (0.02875,), _isma()),
            ("varying coupons", schedule, _COUPON_RATES, _isma()),
            ("stub date", _stub_schedule(), _COUPON_RATES, Actual360()),
        ):
            checks.close(price(copy(sch), coupons, dc), price(sch, coupons, dc), 1.0e-6, name)


def test_risky_bond_with_given_dates() -> None:
    today = date(22, Month.November, 2005)
    set_evaluation_date(today)

    default_probability = FlatHazardRate.with_settlement_days(0, TARGET(), SimpleQuote(0.1), Actual360())
    risk_free = FlatForward(today, SimpleQuote(0.02), Actual360())
    bond = FixedRateBond(
        1,
        _FACE_AMOUNT,
        _backward(
            date(30, Month.November, 2004),
            date(30, Month.November, 2008),
            _government_bond(),
        ),
        _COUPON_RATES,
        _isma(),
        _MODIFIED_FOLLOWING,
        100.0,
        date(20, Month.November, 2004),
    )
    bond.set_pricing_engine(RiskyBondEngine(default_probability, 0.4, risk_free))

    with Checks() as checks:
        checks.close(bond.npv(), 888458.819055, 1.0e-6, "NPV")
        checks.close(bond.clean_price(), 87.407883, 1.0e-6, "clean price")


def test_fixed_rate_bond_with_arbitrary_schedule() -> None:
    today = date(1, Month.January, 2019)
    set_evaluation_date(today)
    schedule = Schedule(
        [
            date(1, Month.February, 2019),
            date(7, Month.February, 2019),
            date(1, Month.April, 2019),
            date(27, Month.May, 2019),
        ],
        calendar=NullCalendar(),
        convention=_UNADJUSTED,
    )
    bond = FixedRateBond(3, 100.0, schedule, [0.01], Actual365Fixed(), _FOLLOWING, 100.0)
    assert bond.frequency() == Frequency.NoFrequency

    bond.set_pricing_engine(DiscountingBondEngine(flat_rate(0.03, Actual360(), today)))
    bond.clean_price()


def test_thirty360_bond_with_settlement_on_31st() -> None:
    """The bond with the cusip 3130A0X70 against values of Bloomberg."""
    set_evaluation_date(date(28, Month.July, 2017))
    settlement = date(31, Month.July, 2017)
    dc = Thirty360(Thirty360Convention.USA)
    schedule = Schedule.from_rule(
        date(13, Month.February, 2014),
        date(13, Month.August, 2018),
        Period.from_frequency(_SEMIANNUAL),
        _government_bond(),
        _UNADJUSTED,
        _UNADJUSTED,
        DateGeneration.Forward,
        False,
    )
    bond = FixedRateBond(1, 100.0, schedule, [0.015], dc, _UNADJUSTED, 100.0)

    with Checks() as checks:
        y = BondFunctions.bond_yield(bond, _clean(100.0), dc, _COMPOUNDED, _SEMIANNUAL, settlement)
        checks.close(y, 0.015, 1e-4, "yield")
        rate = InterestRate(y, dc, _COMPOUNDED, _SEMIANNUAL)
        duration = BondFunctions.duration_from_yield(bond, rate, Duration.Macaulay, settlement)
        checks.close(duration, 1.022, 1e-3, "duration")
        convexity = BondFunctions.convexity_from_yield(bond, rate, settlement) / 100
        checks.close(convexity, 0.015, 1e-3, "convexity")
        checks.close(BondFunctions.accrued_amount(bond, settlement), 0.7, 1e-6, "accrued")


def test_fixing_convention() -> None:
    """22 June 2024 is a Saturday: with no fixing days its coupon is fixed on the Friday or on the Monday."""
    today = date(1, Month.January, 2024)
    set_evaluation_date(today)
    schedule = Schedule.from_rule(
        date(22, Month.March, 2024),
        date(22, Month.December, 2024),
        Period.from_frequency(Frequency.Quarterly),
        Australia(),
        _UNADJUSTED,
        _UNADJUSTED,
        DateGeneration.Forward,
        False,
    )
    index = AUDLibor(Period(3, TimeUnit.Months), flat_rate(0.05, Actual365Fixed(), today))

    # the default is Preceding
    preceding = FloatingRateBond(0, 100.0, schedule, index, Actual365Fixed(), _FOLLOWING, 0)
    following = FloatingRateBond(
        0,
        100.0,
        schedule,
        index,
        Actual365Fixed(),
        _FOLLOWING,
        0,
        (1.0,),
        (0.0,),
        None,
        None,
        False,
        100.0,
        None,
        None,
        None,
        _UNADJUSTED,
        False,
        _FOLLOWING,
    )

    def fixing_dates(bond: FloatingRateBond) -> list[Date]:
        return [
            coupon.fixing_date()
            for coupon in bond.cashflows()
            if isinstance(coupon, FloatingRateCoupon)
            and coupon.accrual_start_date() == date(22, Month.June, 2024)
        ]

    assert fixing_dates(preceding) == [date(21, Month.June, 2024)]
    assert fixing_dates(following) == [date(24, Month.June, 2024)]
