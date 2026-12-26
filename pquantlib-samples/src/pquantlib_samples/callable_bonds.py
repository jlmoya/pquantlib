"""CallableBonds sample: a callable fixed-rate bond in the Hull-White model, for some volatilities, beside Bloomberg's numbers.

# C++ parity: Examples/CallableBonds/CallableBonds.cpp (v1.44.1).
"""

from __future__ import annotations

import sys
from typing import Final

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.callable_bond import CallableFixedRateBond
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.tree_callable_bond_engine import TreeCallableFixedRateBondEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

# volatility of the model, and Bloomberg's price and yield for it
_CASES: Final = (
    (sys.float_info.epsilon, "96.50 / 5.47"),
    (0.01, "95.68 / 5.66"),
    (0.03, "92.34 / 6.49"),
    (0.06, "87.16 / 7.83"),
    (0.12, "77.31 / 10.65"),
)


def _callable_bond() -> CallableFixedRateBond:
    # The bond can be called every quarter.
    call_date = Date.from_ymd(15, Month.September, 2006)
    calls: list[Callability] = []
    for _ in range(24):
        calls.append(Callability(BondPrice(100.0, BondPriceType.Clean), CallabilityType.Call, call_date))
        call_date = NullCalendar().advance(call_date, 3, TimeUnit.Months)

    issue_date = Date.from_ymd(16, Month.September, 2004)
    schedule = Schedule.from_rule(
        issue_date,
        Date.from_ymd(15, Month.September, 2012),
        Period.from_frequency(Frequency.Quarterly),
        UnitedStates(UnitedStates.Market.GovernmentBond),
        BusinessDayConvention.Unadjusted,
        BusinessDayConvention.Unadjusted,
        DateGeneration.Backward,
        False,
    )
    # Bloomberg uses 30/360 for this bond, which cannot give the constant coupons that it shows.
    return CallableFixedRateBond(
        3,
        100.0,
        schedule,
        [0.0465],
        ActualActual(Convention.Bond),
        BusinessDayConvention.Unadjusted,
        100.0,
        issue_date,
        calls,
    )


def run() -> None:
    today = Date.from_ymd(16, Month.October, 2007)
    ObservableSettings().evaluation_date = today
    for line in (
        "",
        "Pricing a callable fixed rate bond using",
        "Hull White model w/ reversion parameter = 0.03",
        "BAC4.65 09/15/12  ISIN: US06060WBJ36",
        "roughly five year tenor, quarterly coupon and call dates",
        f"reference date is : {today}",
        "",
    ):
        print(line)

    # The curve entered into Bloomberg is flat at 5.5%, compounded semiannually.
    day_counter = ActualActual(Convention.Bond)
    curve = FlatForward.from_rate(today, 0.055, day_counter, Compounding.Compounded, Frequency.Semiannual)
    bond = _callable_bond()
    grid_intervals = 40
    for sigma, bloomberg in _CASES:
        bond.set_pricing_engine(TreeCallableFixedRateBondEngine(HullWhite(curve, 0.03, sigma), grid_intervals))
        bond_yield = bond.yield_rate(day_counter, Compounding.Compounded, Frequency.Quarterly, 1e-8, 1000)
        print(f"sigma/vol (%) = {100.0 * sigma:.2f}")
        print(f"QuantLib price/yld (%)  {bond.clean_price():.2f} / {100.0 * bond_yield:.2f}")
        print(f"Bloomberg price/yld (%) {bloomberg}")
        print()


if __name__ == "__main__":
    run()
