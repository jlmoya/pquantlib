"""Repo sample: the forward price of a bond in a repo.

The sample reproduces the FINCAD example ``aaBondFwd()``: a 10-year 8% semiannual bond is bought and sold forward, with
a flat repo rate of 5%.

# C++ parity: Examples/Repo/Repo.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.bond_forward import BondForward
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.position import PositionType
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule


def run() -> None:
    print()
    repo_settlement_date = Date.from_ymd(14, Month.February, 2000)
    repo_delivery_date = Date.from_ymd(15, Month.August, 2000)
    repo_day_counter = Actual360()
    ObservableSettings().evaluation_date = repo_settlement_date

    # A bond of ten years; the term does not matter. FINCAD does not say which calendar and settlement days it uses,
    # and the latter may affect the accrued amount.
    bond_issue_date = Date.from_ymd(15, Month.September, 1995)
    bond_calendar = NullCalendar()
    bond_day_counter = Thirty360(Convention.BondBasis)
    bond_convention = BusinessDayConvention.Unadjusted
    bond = FixedRateBond(
        0,
        100.0,
        Schedule.from_rule(
            bond_issue_date,
            Date.from_ymd(15, Month.September, 2005),
            Period.from_frequency(Frequency.Semiannual),
            bond_calendar,
            bond_convention,
            bond_convention,
            DateGeneration.Backward,
            False,
        ),
        [0.08],
        bond_day_counter,
        bond_convention,
        100.0,
        bond_issue_date,
    )
    bond_terms = (bond_day_counter, Compounding.Compounded, Frequency.Semiannual)
    bond_yield = bond.yield_from_price(BondPrice(89.97693786, BondPriceType.Clean), *bond_terms)
    bond_curve = FlatForward.from_rate(repo_settlement_date, bond_yield, *bond_terms)
    bond.set_pricing_engine(DiscountingBondEngine(bond_curve))

    strike = 91.5745
    repo_curve = FlatForward.from_rate(
        repo_settlement_date, 0.05, repo_day_counter, Compounding.Simple, Frequency.Annual
    )
    forward = BondForward(
        repo_settlement_date,
        repo_delivery_date,
        PositionType.Long,
        strike,
        0,
        repo_day_counter,
        bond_calendar,
        bond_convention,
        bond,
        repo_curve,
        repo_curve,
    )
    spot_income = forward.spot_income(repo_curve)
    implied_yield = forward.implied_yield(
        bond.dirty_price(), strike, repo_settlement_date, Compounding.Simple, repo_day_counter
    )
    repo_rate = repo_curve.zero_rate(
        repo_delivery_date, Compounding.Simple, Frequency.Annual, result_day_counter=repo_day_counter
    )

    print(f"Underlying bond clean price: {bond.clean_price():g}")
    print(f"Underlying bond dirty price: {bond.dirty_price():g}")
    print(f"Underlying bond accrued at settlement: {bond.accrued_amount(repo_settlement_date):g}")
    print(f"Underlying bond accrued at delivery:   {bond.accrued_amount(repo_delivery_date):g}")
    print(f"Underlying bond spot income: {spot_income:g}")
    print(f"Underlying bond fwd income:  {spot_income / repo_curve.discount(repo_delivery_date):g}")
    print(f"Repo strike: {strike:g}")
    print(f"Repo NPV:    {forward.npv():g}")
    print(f"Repo clean forward price: {forward.clean_forward_price():g}")
    print(f"Repo dirty forward price: {forward.forward_price():g}")
    print(f"Repo implied yield: {implied_yield}")
    print(f"Market repo rate:   {repo_rate}")
    print()

    print("Compare with example given at ")
    print("http://www.fincad.com/support/developerFunc/mathref/BFWD.htm")
    print("Clean forward price = 88.2408")
    print()
    print("In that example, it is unknown what bond calendar they are")
    print("using, as well as settlement Days. For that reason, I have")
    print("made the simplest possible assumptions here: NullCalendar")
    print("and 0 settlement days.")


if __name__ == "__main__":
    run()
