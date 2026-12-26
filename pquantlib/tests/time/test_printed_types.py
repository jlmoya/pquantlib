"""What the types of dates, cash flows and instruments look like in a message."""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Final

import pytest

from pquantlib.cashflows.duration import Duration
from pquantlib.cashflows.replication import Replication
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.instruments.cap_floor import CapFloorType
from pquantlib.instruments.double_barrier_option import DoubleBarrierType
from pquantlib.instruments.irregular_swaption import IrregularSettlement
from pquantlib.instruments.perpetual_futures import PerpetualFuturesFundingType, PerpetualFuturesPayoffType
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType
from pquantlib.instruments.yoy_inflation_capfloor import YoYInflationCapFloorType
from pquantlib.math.optimization.end_criteria import Type as EndCriteriaType
from pquantlib.payoffs import OptionType
from pquantlib.position import PositionType
from pquantlib.pricingengines.conundrum_pricer import YieldCurveModel
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.futures_rate_helper import FuturesType
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.bespoke_calendar import BespokeCalendar
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from pquantlib.time.weekday import Weekday

_CASES: Final[dict[str, Any]] = {c["name"]: c["expected"] for c in load("java/time/printed/types")["cases"]}
_PRINTED: Final[dict[str, list[str]]] = {**_CASES["time"], **_CASES["cash flows and instruments"]}
_NYSE: Final = UnitedStates(UnitedStates.Market.NYSE)

_CHOICES: Final[dict[str, type[IntEnum]]] = {
    "averages": AverageType, "barriers": BarrierType, "business day conventions": BusinessDayConvention,
    "caps": CapFloorType, "compounding": Compounding, "double barriers": DoubleBarrierType, "durations": Duration,
    "end criteria": EndCriteriaType, "futures": FuturesType, "inflation caps": YoYInflationCapFloorType,
    "irregular settlements": IrregularSettlement.Type, "months": Month, "options": OptionType,
    "perpetual fundings": PerpetualFuturesFundingType, "perpetual payoffs": PerpetualFuturesPayoffType,
    "pillars": PillarChoice, "positions": PositionType, "replications": Replication, "rules": DateGeneration,
    "settlement methods": SettlementMethod, "settlements": SettlementType, "swaps": SwapType,
    "volatility types": VolatilityType, "weekdays": Weekday, "yield curve models": YieldCurveModel,
}


@pytest.mark.parametrize("name", _CHOICES)
def test_choices(name: str) -> None:
    assert sorted(str(choice) for choice in _CHOICES[name]) == sorted(_PRINTED[name])


def test_dates() -> None:
    frequencies = [
        Frequency.NoFrequency, Frequency.Once, Frequency.Annual, Frequency.Semiannual, Frequency.EveryFourthMonth,
        Frequency.Quarterly, Frequency.Bimonthly, Frequency.Monthly, Frequency.EveryFourthWeek, Frequency.Biweekly,
        Frequency.Weekly, Frequency.Daily, Frequency.OtherFrequency,
    ]
    assert [str(f) for f in frequencies] == _PRINTED["frequencies"]
    assert [str(u) for u in TimeUnit] == _PRINTED["time units"]
    periods = [
        Period(3, TimeUnit.Months), Period(18, TimeUnit.Months), Period(-2, TimeUnit.Weeks), Period(9, TimeUnit.Days),
        Period(5, TimeUnit.Years), Period(0, TimeUnit.Days),
    ]
    assert [str(p) for p in periods] == _PRINTED["periods"]


def test_calendars_and_day_counters() -> None:
    calendars: list[Calendar] = [TARGET(), _NYSE, JointCalendar([TARGET(), _NYSE]), BespokeCalendar("home")]
    assert [str(c) for c in calendars] == _PRINTED["calendars"][:-1]
    counters: list[DayCounter] = [
        Actual360(), Actual360(include_last_day=True), Thirty360(Convention.BondBasis)
    ]
    assert [str(c) for c in counters] == _PRINTED["day counters"][:-1]


def test_a_message_with_calendars_conventions_and_day_counters() -> None:
    def index(calendar: Calendar, convention: BusinessDayConvention, day_counter: DayCounter) -> SwapIndex:
        five_years, one_year = Period(5, TimeUnit.Years), Period(1, TimeUnit.Years)
        return SwapIndex(
            "own", five_years, 2, EURCurrency(), calendar, one_year, convention, day_counter, Euribor6M()
        )

    modified, half = BusinessDayConvention.ModifiedFollowing, BusinessDayConvention.HalfMonthModifiedFollowing
    others = [
        index(_NYSE, modified, Actual360()), index(TARGET(), half, Actual360()),
        index(TARGET(), modified, Thirty360(Convention.BondBasis)),
    ]
    for other, expected in zip(others, _CASES["swap spread"], strict=True):
        with pytest.raises(LibraryException) as error:
            SwapSpreadIndex("spread", index(TARGET(), modified, Actual360()), other)
        assert error.value.args[0] == expected
