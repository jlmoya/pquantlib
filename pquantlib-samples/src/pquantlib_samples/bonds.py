"""Bonds sample: a zero-coupon, a fixed-rate and a floating-rate bond on bootstrapped curves.

The sample builds a discounting curve from bonds and a forecasting curve from a deposit and swaps, prices the three
bonds, and goes from yield to price and back.

# C++ parity: Examples/Bonds/Bonds.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.yield_.bond_helper import FixedRateBondHelper
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_SETTLEMENT_DAYS: Final = 3

# issue date, maturity, coupon and price of the bonds that make the discounting curve
_BONDS: Final = (
    (Date.from_ymd(15, Month.March, 2005), Date.from_ymd(31, Month.August, 2010), 0.02375, 100.390625),
    (Date.from_ymd(15, Month.June, 2005), Date.from_ymd(31, Month.August, 2011), 0.04625, 106.21875),
    (Date.from_ymd(30, Month.June, 2006), Date.from_ymd(31, Month.August, 2013), 0.03125, 100.59375),
    (Date.from_ymd(15, Month.November, 2002), Date.from_ymd(15, Month.August, 2018), 0.04000, 101.6875),
    (Date.from_ymd(15, Month.May, 1987), Date.from_ymd(15, Month.May, 2038), 0.04500, 102.140625),
)

# years and rate of the swaps, fixed against 6 months
_SWAPS: Final = ((2, 0.0295), (3, 0.0323), (5, 0.0359), (10, 0.0412), (15, 0.0433))


def _curve(reference_date: Date, helpers: Sequence[BootstrapHelper[Any]]) -> PiecewiseYieldCurve:
    # The day counter of the curve converts between dates and times; it need not be that of the bonds.
    return PiecewiseYieldCurve(
        traits=Discount, reference_date=reference_date, instruments=helpers, day_counter=Actual365Fixed()
    )


def _bond_discounting_curve(todays_date: Date) -> PiecewiseYieldCurve:
    """The curve starts today, so that it gives the NPV of a bond as of today and not only its price at settlement.

    A bootstrap needs bonds whose maturities are not too close to each other.
    """
    return _curve(
        todays_date,
        [
            FixedRateBondHelper(
                SimpleQuote(price),
                _SETTLEMENT_DAYS,
                100.0,
                Schedule.from_rule(
                    issue_date,
                    maturity,
                    Period.from_frequency(Frequency.Semiannual),
                    TARGET(),
                    BusinessDayConvention.Unadjusted,
                    BusinessDayConvention.Unadjusted,
                    DateGeneration.Backward,
                    False,
                ),
                [coupon],
                ActualActual(ActualActualConvention.Bond),
                BusinessDayConvention.Unadjusted,
                100.0,
                issue_date,
            )
            for issue_date, maturity, coupon, price in _BONDS
        ],
    )


def _depo_swap_curve(todays_date: Date) -> PiecewiseYieldCurve:
    calendar = TARGET()
    fixing_days = 2
    helpers: list[BootstrapHelper[Any]] = [
        DepositRateHelper(
            SimpleQuote(0.03385),
            Period(6, TimeUnit.Months),
            fixing_days,
            calendar,
            BusinessDayConvention.ModifiedFollowing,
            True,
            Actual360(),
        )
    ]
    floating_leg_index = Euribor.six_months()
    helpers += [
        SwapRateHelper(
            SimpleQuote(rate),
            Period(years, TimeUnit.Years),
            calendar,
            Frequency.Annual,
            BusinessDayConvention.Unadjusted,
            Thirty360(Thirty360Convention.European),
            floating_leg_index,
        )
        for years, rate in _SWAPS
    ]
    # The curve starts at spot; it could as well start today, like the other one.
    return _curve(calendar.advance(todays_date, fixing_days, TimeUnit.Days), helpers)


def _row(name: str, *columns: str) -> None:
    print(f"{name:>18}" + "".join(f"{column:>10}" for column in columns))


def _percent(x: float) -> str:
    return f"{100.0 * x:.2f} %"


def run() -> None:
    print()
    calendar = TARGET()
    settlement_date = Date.from_ymd(18, Month.September, 2008)
    todays_date = calendar.advance(settlement_date, -_SETTLEMENT_DAYS, TimeUnit.Days)
    ObservableSettings().evaluation_date = todays_date
    print(f"Today: {todays_date.weekday()}, {todays_date}")
    print(f"Settlement date: {settlement_date.weekday()}, {settlement_date}")

    bond_engine = DiscountingBondEngine(_bond_discounting_curve(todays_date))
    face_amount = 100.0

    zero_coupon_bond = ZeroCouponBond(
        _SETTLEMENT_DAYS,
        TARGET(),
        face_amount,
        Date.from_ymd(15, Month.August, 2013),
        BusinessDayConvention.Following,
        116.92,
        Date.from_ymd(15, Month.August, 2003),
    )
    zero_coupon_bond.set_pricing_engine(bond_engine)

    # fixed 4.5%
    fixed_rate_bond = FixedRateBond(
        _SETTLEMENT_DAYS,
        face_amount,
        Schedule.from_rule(
            Date.from_ymd(15, Month.May, 2007),
            Date.from_ymd(15, Month.May, 2017),
            Period.from_frequency(Frequency.Annual),
            TARGET(),
            BusinessDayConvention.Unadjusted,
            BusinessDayConvention.Unadjusted,
            DateGeneration.Backward,
            False,
        ),
        [0.045],
        ActualActual(ActualActualConvention.Bond),
        BusinessDayConvention.ModifiedFollowing,
        100.0,
        Date.from_ymd(15, Month.May, 2007),
    )
    fixed_rate_bond.set_pricing_engine(bond_engine)

    # 6-month Euribor + 0.1%
    euribor_6m = Euribor(Period(6, TimeUnit.Months), _depo_swap_curve(todays_date))
    euribor_6m.add_fixing(Date.from_ymd(18, Month.October, 2007), 0.026)
    euribor_6m.add_fixing(Date.from_ymd(17, Month.April, 2008), 0.028)
    floating_rate_bond = FloatingRateBond(
        _SETTLEMENT_DAYS,
        face_amount,
        Schedule.from_rule(
            Date.from_ymd(21, Month.October, 2005),
            Date.from_ymd(21, Month.October, 2010),
            Period.from_frequency(Frequency.Semiannual),
            TARGET(),
            BusinessDayConvention.Unadjusted,
            BusinessDayConvention.Unadjusted,
            DateGeneration.Backward,
            True,
        ),
        euribor_6m,
        Actual360(),
        BusinessDayConvention.ModifiedFollowing,
        fixing_days=2,
        gearings=[1.0],
        spreads=[0.001],
        in_arrears=False,
        redemption=100.0,
        issue_date=Date.from_ymd(21, Month.October, 2005),
    )
    floating_rate_bond.set_pricing_engine(bond_engine)
    volatility = ConstantOptionletVolatility(
        settlement_days=_SETTLEMENT_DAYS,
        calendar=calendar,
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        volatility=0.0,
        day_counter=Actual365Fixed(),
    )
    set_coupon_pricer(floating_rate_bond.cashflows(), BlackIborCouponPricer(volatility))

    bonds = (zero_coupon_bond, fixed_rate_bond, floating_rate_bond)
    coupon_bonds = (fixed_rate_bond, floating_rate_bond)
    terms = (Actual360(), Compounding.Compounded, Frequency.Annual)
    rule = "-" * 48

    print()
    _row("", "ZC", "Fixed", "Floating")
    print(rule)
    _row("Net present value", *(f"{bond.npv():.2f}" for bond in bonds))
    _row("Clean price", *(f"{bond.clean_price():.2f}" for bond in bonds))
    _row("Dirty price", *(f"{bond.dirty_price():.2f}" for bond in bonds))
    _row("Accrued coupon", *(f"{bond.accrued_amount():.2f}" for bond in bonds))
    _row("Previous coupon", "N/A", *(_percent(bond.previous_coupon_rate()) for bond in coupon_bonds))
    _row("Next coupon", "N/A", *(_percent(bond.next_coupon_rate()) for bond in coupon_bonds))
    _row("Yield", *(_percent(bond.yield_rate(*terms)) for bond in bonds))
    print()

    print("Sample indirect computations (for the floating rate bond): ")
    print(rule)
    price_of_yield = floating_rate_bond.clean_price_from_yield(
        floating_rate_bond.yield_rate(*terms), *terms, settlement_date
    )
    print(f"Yield to Clean Price: {price_of_yield:.2f}")
    yield_of_price = floating_rate_bond.yield_from_price(
        BondPrice(floating_rate_bond.clean_price(), BondPriceType.Clean), *terms, settlement_date
    )
    print(f"Clean Price to Yield: {_percent(yield_of_price)}")
    print()


if __name__ == "__main__":
    run()
