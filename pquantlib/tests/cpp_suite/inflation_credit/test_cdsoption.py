"""The value of an option on a credit default swap at the money.

# C++ parity: test-suite/cdsoption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.cds_option import CdsOption
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide
from pquantlib.pricingengines.credit.black_cds_option_engine import BlackCdsOptionEngine
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date, set_evaluation_date


def test_cached() -> None:
    today = date(10, Month.December, 2007)
    set_evaluation_date(today)
    calendar = TARGET()
    day_counter = Actual360()
    convention = BusinessDayConvention.ModifiedFollowing
    risk_free = FlatForward.from_rate(today, 0.02, day_counter)
    expiry = calendar.advance(today, 9, TimeUnit.Months)
    start = calendar.advance(expiry, 1, TimeUnit.Months)
    schedule = Schedule.from_rule(
        start,
        calendar.advance(start, 7, TimeUnit.Years),
        Period.from_frequency(Frequency.Quarterly),
        calendar,
        convention,
        convention,
        DateGeneration.Forward,
        False,
    )
    recovery = 0.4
    probability = FlatHazardRate.with_settlement_days(0, calendar, SimpleQuote(0.001), day_counter)
    swap_engine = MidPointCdsEngine(probability, recovery, risk_free)

    def swap(side: ProtectionSide, spread: float) -> CreditDefaultSwap:
        result = CreditDefaultSwap(side, 1000000.0, spread, schedule, convention, day_counter)
        result.set_pricing_engine(swap_engine)
        return result

    strike = swap(ProtectionSide.Seller, 0.001).fair_spread()
    with Checks() as check:
        for side in (ProtectionSide.Seller, ProtectionSide.Buyer):
            option = CdsOption(swap(side, strike), EuropeanExercise(expiry))
            option.set_pricing_engine(
                BlackCdsOptionEngine(probability, recovery, risk_free, SimpleQuote(0.20))
            )
            check.close(option.npv(), 270.976348, 1.0e-5, side)
