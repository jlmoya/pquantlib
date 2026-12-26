"""Cases of the C++ test suite for vanilla swaps.

# C++ parity: test-suite/swap.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor, Euribor6M
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit


class _CommonVars:
    """# C++ parity: ``CommonVars`` (swap.cpp:52-106)."""

    def __init__(self, nominal: float = 100.0) -> None:
        self.nominal = nominal
        self.calendar = TARGET()
        today = self.calendar.adjust(ObservableSettings().evaluation_date_or_today())
        self.settlement = self.calendar.advance(today, 2, TimeUnit.Days)
        self.curve = FlatForward.from_rate(self.settlement, 0.05, Actual365Fixed())
        self.index = Euribor(Period(6, TimeUnit.Months), self.curve)

    def make_swap(self, length: int, fixed_rate: float, floating_spread: float) -> VanillaSwap:
        unadjusted, modified = BusinessDayConvention.Unadjusted, BusinessDayConvention.ModifiedFollowing
        maturity = self.calendar.advance(self.settlement, length, TimeUnit.Years, modified)
        fixed, floating = (
            Schedule.from_rule(
                self.settlement, maturity, tenor, self.calendar, c, c, DateGeneration.Forward, False
            )
            for tenor, c in (
                (Period(1, TimeUnit.Years), unadjusted),
                (Period(6, TimeUnit.Months), modified),
            )
        )
        swap = VanillaSwap(
            SwapType.Payer,
            self.nominal,
            fixed,
            fixed_rate,
            Thirty360(Convention.BondBasis),
            floating,
            self.index,
            floating_spread,
            self.index.day_counter(),
        )
        swap.set_pricing_engine(DiscountingSwapEngine(self.curve))
        return swap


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


def test_zero_bps_fair_rate_and_spread() -> None:
    swap = _CommonVars(nominal=0.0).make_swap(10, 0.0, 0.0)
    assert not swap.is_expired()
    assert swap.leg_bps(0) == 0.0
    assert swap.leg_bps(1) == 0.0
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_rate()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_spread()


def test_expired_swap_fair_rate_and_spread() -> None:
    v = _CommonVars()
    swap = v.make_swap(10, 0.0, 0.0)
    ObservableSettings().evaluation_date = v.settlement + Period(20, TimeUnit.Years)
    assert swap.is_expired()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_rate()
    with pytest.raises(LibraryException, match="result not available"):
        swap.fair_spread()
