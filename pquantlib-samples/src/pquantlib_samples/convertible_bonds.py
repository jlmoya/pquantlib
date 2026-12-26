"""ConvertibleBonds sample: a convertible bond with a soft call, a put and dividends, on seven binomial trees.

# C++ parity: Examples/ConvertibleBonds/ConvertibleBonds.cpp (v1.44.1).
"""

from __future__ import annotations

from typing import Final

from pquantlib.cashflows.dividend import Dividend, FixedDividend
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.bonds.convertible_bonds import ConvertibleFixedCouponBond
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.soft_callability import SoftCallability
from pquantlib.methods.lattices.binomial_tree import (
    AdditiveEQPBinomialTree,
    CoxRossRubinstein,
    JarrowRudd,
    Joshi4,
    LeisenReimer,
    Tian,
    Trigeorgis,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.bond.binomial_convertible_engine import (
    BinomialConvertibleEngine,
    ConvertibleTreeBuilder,
)
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import rate

_TREES: Final[tuple[tuple[str, ConvertibleTreeBuilder], ...]] = (
    ("Jarrow-Rudd", JarrowRudd),
    ("Cox-Ross-Rubinstein", CoxRossRubinstein),
    ("Additive equiprobabilities", AdditiveEQPBinomialTree),
    ("Trigeorgis", Trigeorgis),
    ("Tian", Tian),
    ("Leisen-Reimer", LeisenReimer),
    ("Joshi", Joshi4),
)


def _row(tree: str, european: str, american: str) -> None:
    print(f"{tree:<35}{european:<14}{american:<14}")


def run(todays_date: Date | None = None) -> None:
    """Price the bonds as of ``todays_date``; without it as of the date of the computer, as in C++."""
    print()
    underlying = 36.0
    dividend_yield = 0.02
    risk_free_rate = 0.06
    volatility = 0.20
    settlement_days = 3
    length = 5
    redemption = 100.0
    conversion_ratio = redemption / underlying  # at the money

    calendar = TARGET()
    today = calendar.adjust(todays_date if todays_date is not None else Date.todays_date())
    ObservableSettings().evaluation_date = today
    settlement_date = calendar.advance(today, settlement_days, TimeUnit.Days)
    exercise_date = calendar.advance(settlement_date, length, TimeUnit.Years)
    issue_date = calendar.advance(exercise_date, -length, TimeUnit.Years)
    schedule = Schedule.from_rule(
        issue_date,
        exercise_date,
        Period.from_frequency(Frequency.Annual),
        calendar,
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Backward,
        False,
    )

    # calls after 2 and 4 years, if the stock is above 120% of the conversion price, and a put after 3 years
    callability: list[Callability] = [
        *(
            SoftCallability(BondPrice(price, BondPriceType.Clean), schedule.date(years), 1.20)
            for years, price in ((2, 101.5), (4, 100.85))
        ),
        Callability(BondPrice(105.0, BondPriceType.Clean), CallabilityType.Put, schedule.date(3)),
    ]

    # dividends every 6 months
    dividends: list[Dividend] = []
    date = today + Period(6, TimeUnit.Months)
    while date < exercise_date:
        dividends.append(FixedDividend(1.0, date))
        date += Period(6, TimeUnit.Months)

    day_counter = Actual365Fixed()
    print(f"option type = {OptionType.Put}")
    print(f"Time to maturity = {day_counter.year_fraction(settlement_date, exercise_date):g}")
    print(f"Underlying price = {underlying:g}")
    print(f"Risk-free interest rate = {rate(risk_free_rate)}")
    print(f"Dividend yield = {rate(dividend_yield)}")
    print(f"Volatility = {rate(volatility)}")
    print()
    print()
    double_rule = "=" * 63
    print(double_rule)
    print("Tsiveriotis-Fernandes method")
    print(double_rule)
    _row("Tree type", "European", "American")
    print("-" * 63)

    process = BlackScholesMertonProcess(
        x0=SimpleQuote(underlying),
        dividend_ts=FlatForward.from_rate(settlement_date, dividend_yield, day_counter),
        risk_free_ts=FlatForward.from_rate(settlement_date, risk_free_rate, day_counter),
        black_vol_ts=BlackConstantVol(
            reference_date=settlement_date, calendar=calendar, volatility=volatility, day_counter=day_counter
        ),
    )

    def bond(exercise: Exercise) -> ConvertibleFixedCouponBond:
        return ConvertibleFixedCouponBond(
            exercise=exercise,
            conversion_ratio=conversion_ratio,
            callability=callability,
            issue_date=issue_date,
            settlement_days=settlement_days,
            coupons=[0.05],
            day_counter=Thirty360(Convention.BondBasis),
            schedule=schedule,
            redemption=redemption,
        )

    european_bond = bond(EuropeanExercise(exercise_date))
    american_bond = bond(AmericanExercise(settlement_date, exercise_date))
    credit_spread = SimpleQuote(0.005)
    for name, tree in _TREES:
        engine = BinomialConvertibleEngine(tree, process, 801, credit_spread, dividends)
        european_bond.set_pricing_engine(engine)
        american_bond.set_pricing_engine(engine)
        _row(name, f"{european_bond.npv():.6f}", f"{american_bond.npv():.6f}")
    print(double_rule)


if __name__ == "__main__":
    run()
