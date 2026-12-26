"""Cases of the C++ test suite for vanilla swaps.

# C++ parity: test-suite/swap.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def test_spot_date_from_non_business_evaluation_date() -> None:
    # a Saturday
    today = Date.from_ymd(20, Month.June, 2026)
    ObservableSettings().evaluation_date = today
    index = Euribor6M()
    expected = index.fixing_calendar().advance(today, 2, TimeUnit.Days)
    make = MakeVanillaSwap(Period(5, TimeUnit.Years), index).with_fixed_rate(0.03).with_settlement_days(2)
    assert make.build().start_date() == expected


def test_settlement_calendar() -> None:
    # the next day is a holiday in the United States and not in the TARGET calendar
    today = Date.from_ymd(2, Month.July, 2026)
    ObservableSettings().evaluation_date = today
    index = Euribor6M()
    settlement_calendar = JointCalendar([TARGET(), UnitedStates(UnitedStates.Market.Settlement)])
    expected = settlement_calendar.advance(today, 2, TimeUnit.Days)
    make = MakeVanillaSwap(Period(5, TimeUnit.Years), index).with_fixed_rate(0.03).with_settlement_days(2)
    assert make.with_settlement_calendar(settlement_calendar).build().start_date() == expected
    assert expected != index.fixing_calendar().advance(today, 2, TimeUnit.Days)
