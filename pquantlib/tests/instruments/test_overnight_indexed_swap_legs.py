"""Payment dates, amounts and results of both legs of OvernightIndexedSwap, compared with C++.

C++ probe: migration-harness/cpp/probes/java/instruments/overnight_indexed_swap_legs_probe.cpp.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.cpp_text import with_iso_dates
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/instruments/overnight/indexed/swap/legs")["cases"]
_TODAY = Date.from_ymd(5, Month.February, 2025)
_CALENDARS: dict[str, Calendar | None] = {"": None, "TARGET": TARGET(), "UK settlement": UnitedKingdom()}
_RATES: dict[str, dict[str, Any]] = {
    "lookback": {"lookback_days": 2, "lockout_days": 1, "apply_observation_shift": True},
    "simple": {"averaging_method": RateAveraging.Simple},
    "telescopic": {"telescopic_value_dates": True},
}
_STEPS = [100.0, 80.0, 60.0, 40.0]


def _schedule(start: Date, tenor: Period, calendar: Calendar, convention: BusinessDayConvention) -> Schedule:
    end = start + Period(2, TimeUnit.Years)
    return Schedule.from_rule(start, end, tenor, calendar, convention, convention, DateGeneration.Backward, False)


def _swap(inputs: dict[str, Any]) -> OvernightIndexedSwap:
    all_arguments = "rates" in inputs
    if all_arguments:
        start, convention = Date.from_ymd(18, Month.April, 2025), BusinessDayConvention.Unadjusted
        payment: dict[str, Any] = {
            "payment_lag": 3,
            "payment_adjustment": BusinessDayConvention.Preceding,
            "payment_calendar": TARGET(),
            **_RATES[inputs["rates"]],
        }
    else:
        start, convention = Date(inputs["start"]), BusinessDayConvention[inputs["convention"]]
        payment = {
            "payment_lag": inputs["lag"],
            "payment_adjustment": BusinessDayConvention[inputs["adjustment"]],
            "payment_calendar": _CALENDARS[inputs["calendar"]],
        }
    overnight_convention = (
        BusinessDayConvention.Following if convention == BusinessDayConvention.ModifiedFollowing else convention
    )
    fixed = _schedule(start, Period(1, TimeUnit.Years), UnitedStates(UnitedStates.Market.SOFR), convention)
    overnight = _schedule(start, Period(6, TimeUnit.Months), UnitedKingdom(), overnight_convention)
    index = Sofr(FlatForward.from_rate(_TODAY, 0.035, Actual365Fixed()))

    constructor: str = inputs["constructor"]
    several = constructor.startswith("nominals")
    swap_type = SwapType.Receiver if several and not all_arguments else SwapType.Payer
    nominal: float | list[float] = _STEPS if several else 100.0
    if constructor.endswith("two schedules"):
        payment["overnight_schedule"] = overnight
        if several:
            nominal = [100.0, 60.0]
            payment["overnight_nominals"] = _STEPS
    else:
        fixed = overnight
    return OvernightIndexedSwap(swap_type, nominal, fixed, 0.0325, Actual360(), index, 0.0010, **payment)


def _check_leg(leg: list[CashFlow], expected: list[dict[str, Any]]) -> None:
    assert [cf.date().serial_number() for cf in leg] == [e["date"] for e in expected]
    for cf, e in zip(leg, expected, strict=True):
        tolerance.tight(cf.amount(), e["amount"])


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c["name"])
def test_matches_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    expected = case["expected"]
    if "error" in expected:
        with pytest.raises(LibraryException) as error:
            _swap(case["inputs"])
        assert str(error.value) == with_iso_dates(expected["error"])
        return
    swap = _swap(case["inputs"])
    swap.set_pricing_engine(DiscountingSwapEngine(FlatForward.from_rate(_TODAY, 0.030, Actual365Fixed())))
    assert swap.payment_convention().name == expected["payment_convention"]
    calendar = swap.payment_calendar()
    assert ("" if calendar is None else calendar.name()) == expected["payment_calendar"]
    assert swap.payment_lag() == expected["payment_lag"]
    _check_leg(swap.fixed_leg(), expected["fixed"])
    _check_leg(swap.overnight_leg(), expected["overnight"])
    results = {
        "npv": swap.npv,
        "fixed_npv": swap.fixed_leg_npv,
        "overnight_npv": swap.overnight_leg_npv,
        "fixed_bps": swap.fixed_leg_bps,
        "overnight_bps": swap.overnight_leg_bps,
        "fair_rate": swap.fair_rate,
        "fair_spread": swap.fair_spread,
    }
    compared = {"payment_convention", "payment_calendar", "payment_lag", "fixed", "overnight", *results}
    assert compared == set(expected)
    for name, result in results.items():
        tolerance.tight(result(), expected[name], reason=name)
