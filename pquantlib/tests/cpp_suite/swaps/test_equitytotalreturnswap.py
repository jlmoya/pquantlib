"""Swaps of the total return of an equity index against interest.

# C++ parity: test-suite/equitytotalreturnswap.cpp (v1.44.1).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.currencies.america import USDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.instruments.equity_total_return_swap import EquityTotalReturnSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import EmptyCalendar
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_SOFR_FIXINGS = [
    (3, 0.03),
    (4, 0.031),
    (5, 0.031),
    (6, 0.031),
    (9, 0.032),
    (10, 0.033),
    (11, 0.033),
    (12, 0.033),
    (13, 0.033),
    (17, 0.033),
    (18, 0.034),
    (19, 0.034),
    (20, 0.034),
    (23, 0.034),
    (24, 0.034),
    (25, 0.034),
    (26, 0.034),
]

_JANUARY_5 = Date.from_ymd(5, Month.January, 2023)
_JANUARY_31 = Date.from_ymd(31, Month.January, 2023)
_APRIL_5 = Date.from_ymd(5, Month.April, 2023)
_APRIL_30 = Date.from_ymd(30, Month.April, 2023)

# type, start, end, overnight index or Libor, margin, gearing, payment delay
_SWAPS = [
    (SwapType.Receiver, _JANUARY_5, _APRIL_5, False, 0.0, 1.0, 0),
    (SwapType.Payer, _JANUARY_5, _APRIL_5, False, 0.01, 1.0, 0),
    (SwapType.Payer, _JANUARY_5, _APRIL_5, False, 0.0, 0.0, 0),
    (SwapType.Receiver, _JANUARY_31, _APRIL_30, False, -0.005, 1.0, 2),
    (SwapType.Receiver, _JANUARY_5, _APRIL_5, True, 0.0, 1.0, 0),
    (SwapType.Payer, _JANUARY_5, _APRIL_5, True, 0.01, 1.0, 0),
    (SwapType.Receiver, _JANUARY_31, _APRIL_30, True, -0.005, 1.0, 2),
]


class _CommonVars:
    def __init__(self) -> None:
        self.calendar = UnitedStates(UnitedStates.Market.GovernmentBond)
        self.day_count = Actual365Fixed()
        self.today = self.calendar.adjust(Date.from_ymd(27, Month.January, 2023))
        ObservableSettings().evaluation_date = self.today

        self.interest = flat_rate(0.0375, self.day_count)
        self.dividend = flat_rate(0.005, self.day_count)
        self.spot = SimpleQuote(8700.0)

        self.equity_index = EquityIndex(
            "eqIndex", self.calendar, USDCurrency(), self.interest, self.dividend, self.spot
        )
        self.equity_index.add_fixing(_JANUARY_5, 9010.0)
        self.equity_index.add_fixing(self.today, 8690.0)

        self.sofr = Sofr(self.interest)
        for day, rate in _SOFR_FIXINGS:
            self.sofr.add_fixing(Date.from_ymd(day, Month.January, 2023), rate)

        self.usd_libor = USDLibor(Period(3, TimeUnit.Months), self.interest)
        self.usd_libor.add_fixing(Date.from_ymd(3, Month.January, 2023), 0.035)

        self.discount_engine = DiscountingSwapEngine(self.interest)

    def schedule(self, start: Date, end: Date) -> Schedule:
        return (
            MakeSchedule()
            .from_date(start)
            .to(end)
            .with_tenor(Period(3, TimeUnit.Months))
            .with_calendar(self.calendar)
            .with_convention(BusinessDayConvention.Following)
            .backwards()
            .build()
        )

    def create_trs(
        self,
        swap_type: SwapType,
        schedule: Schedule,
        use_overnight_index: bool,
        margin: float = 0.0,
        nominal: float = 1.0e7,
        gearing: float = 1.0,
        payment_delay: int = 0,
    ) -> EquityTotalReturnSwap:
        if use_overnight_index:
            swap = EquityTotalReturnSwap.with_overnight_index(
                swap_type,
                nominal,
                schedule,
                self.equity_index,
                self.sofr,
                self.day_count,
                margin,
                gearing,
                schedule.calendar,
                BusinessDayConvention.Following,
                payment_delay,
            )
        else:
            swap = EquityTotalReturnSwap.with_ibor_index(
                swap_type,
                nominal,
                schedule,
                self.equity_index,
                self.usd_libor,
                self.day_count,
                margin,
                gearing,
                schedule.calendar,
                BusinessDayConvention.Following,
                payment_delay,
            )
        swap.set_pricing_engine(self.discount_engine)
        return swap


def _leg_npv(leg: Sequence[CashFlow], curve: YieldTermStructure) -> float:
    return sum(cf.amount() * curve.discount(cf.date()) for cf in leg)


@pytest.mark.parametrize(
    ("swap_type", "start", "end", "use_overnight_index", "margin", "gearing", "payment_delay"), _SWAPS
)
def test_fair_margin(
    swap_type: SwapType,
    start: Date,
    end: Date,
    use_overnight_index: bool,
    margin: float,
    gearing: float,
    payment_delay: int,
) -> None:
    common = _CommonVars()
    nominal = 1.0e7
    schedule = common.schedule(start, end)
    trs = common.create_trs(swap_type, schedule, use_overnight_index, margin, nominal, gearing, payment_delay)
    fair_margin = trs.fair_margin()
    par_trs = common.create_trs(
        swap_type, schedule, use_overnight_index, fair_margin, nominal, gearing, payment_delay
    )
    assert abs(par_trs.npv()) <= 1.0e-8, fair_margin


def test_error_when_negative_nominal() -> None:
    common = _CommonVars()
    with pytest.raises(LibraryException, match=re.escape("Nominal cannot be negative")):
        common.create_trs(SwapType.Receiver, common.schedule(_JANUARY_5, _APRIL_5), False, 0.0, -1.0e7)


def test_error_when_no_payment_calendar() -> None:
    common = _CommonVars()
    schedule = Schedule.from_rule(
        _JANUARY_5,
        _APRIL_5,
        Period(3, TimeUnit.Months),
        EmptyCalendar(),
        BusinessDayConvention.Unadjusted,
        BusinessDayConvention.Unadjusted,
        DateGeneration.Backward,
        False,
    )
    with pytest.raises(LibraryException, match=re.escape("Calendar in schedule cannot be empty")):
        common.create_trs(SwapType.Receiver, schedule, False)


def test_equity_leg_npv() -> None:
    common = _CommonVars()
    trs = common.create_trs(SwapType.Receiver, common.schedule(_JANUARY_5, _APRIL_5), False)
    index = trs.equity_index()
    discount = common.interest.discount(_APRIL_5)
    expected = (index.fixing(_APRIL_5) / index.fixing(_JANUARY_5) - 1.0) * trs.nominal() * discount
    assert abs(trs.equity_leg_npv() - expected) <= 1.0e-8


@pytest.mark.parametrize(
    ("swap_type", "start", "end", "use_overnight_index", "margin", "gearing", "payment_delay"), _SWAPS
)
def test_trsnpv(
    swap_type: SwapType,
    start: Date,
    end: Date,
    use_overnight_index: bool,
    margin: float,
    gearing: float,
    payment_delay: int,
) -> None:
    common = _CommonVars()
    tolerance = 1.0e-2
    trs = common.create_trs(
        swap_type, common.schedule(start, end), use_overnight_index, margin, 1.0e7, gearing, payment_delay
    )
    npv = trs.npv()
    scaling = 1.0 if swap_type == SwapType.Receiver else -1.0

    equity_leg_npv = trs.equity_leg_npv()
    assert abs(equity_leg_npv - scaling * _leg_npv(trs.equity_leg(), common.interest)) <= tolerance
    interest_leg_npv = trs.interest_rate_leg_npv()
    assert abs(interest_leg_npv + scaling * _leg_npv(trs.interest_rate_leg(), common.interest)) <= tolerance
    assert abs(npv - (equity_leg_npv + interest_leg_npv)) <= tolerance
