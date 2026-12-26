"""The cases that C++ QuantLib v1.44.1 added to the tests of its callable bonds.

# C++ parity: test-suite/callablebonds.cpp.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.callable_bond import CallableFixedRateBond
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.tree_callable_bond_engine import TreeCallableFixedRateBondEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit


@pytest.mark.parametrize("kind", [CallabilityType.Call, CallabilityType.Put])
def test_unexercisable_callability(kind: CallabilityType) -> None:
    calendar = TARGET()
    today = Date.from_ymd(3, Month.June, 2004)
    ObservableSettings().evaluation_date = today
    curve = FlatForward.from_rate(calendar.advance(today, 3, TimeUnit.Days), 0.032, Actual365Fixed())
    issue_date = calendar.adjust(today - 100)
    rolling = BusinessDayConvention.ModifiedFollowing
    schedule = (
        MakeSchedule()
        .from_date(issue_date)
        .to(calendar.advance(issue_date, 10, TimeUnit.Years))
        .with_calendar(calendar)
        .with_frequency(Frequency.Semiannual)
        .with_convention(rolling)
        .with_rule(DateGeneration.Backward)
        .build()
    )
    engine = TreeCallableFixedRateBondEngine(HullWhite(curve), 240, curve)

    def price(exercises: Sequence[Callability]) -> float:
        bond = CallableFixedRateBond(
            3,
            10000.0,
            schedule,
            [0.05],
            Thirty360(Convention.BondBasis),
            rolling,
            100.0,
            issue_date,
            exercises,
        )
        bond.set_pricing_engine(engine)
        return bond.clean_price()

    coupon_date = schedule.date(8)
    call = kind == CallabilityType.Call
    strike = 100.0 if call else 110.0
    unreachable = 200.0 if call else 0.0
    on_coupon_date = Callability(BondPrice(strike, BondPriceType.Clean), kind, coupon_date)
    expected = price([on_coupon_date])
    for days in range(1, 8):
        early = Callability(BondPrice(unreachable, BondPriceType.Dirty), kind, coupon_date - days)
        assert abs(price([early, on_coupon_date]) - expected) <= 1e-10, days
