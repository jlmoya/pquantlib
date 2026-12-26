"""What MakeVanillaSwap and VanillaSwap do without a payment convention and without a fixed rate, and the start date.

C++ probe: migration-harness/cpp/probes/java/instruments/make_vanilla_swap_defaults_probe.cpp.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap, make_vanilla_swap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import EmptyCalendar
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE = load("java/instruments/make/vanilla/swap/defaults")
_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in _REFERENCE["cases"]}
_UNADJUSTED = BusinessDayConvention.Unadjusted


def _payments(swap: VanillaSwap) -> str:
    """The payment convention and the date of every payment, as the probe writes them."""
    names = {
        BusinessDayConvention.ModifiedFollowing: "Modified Following",
        BusinessDayConvention.Unadjusted: "Unadjusted",
    }
    dates = [cf.date().serial_number() for leg in (swap.fixed_leg(), swap.floating_leg()) for cf in leg]
    return " ".join([names[swap.payment_convention()], *map(str, dates)])


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("payments/")])
def test_payment_dates(name: str) -> None:
    case = _CASES[name]
    index = Euribor6M()
    rows = zip(
        case["inputs"]["evaluation_days"], case["expected"]["make"], case["expected"]["constructor"], strict=True
    )
    for day, make, constructor in rows:
        ObservableSettings().evaluation_date = Date(day)
        swap = (
            MakeVanillaSwap(Period(case["inputs"]["years"], TimeUnit.Years), index, 0.03)
            .with_fixed_leg_convention(_UNADJUSTED)
            .with_fixed_leg_termination_date_convention(_UNADJUSTED)
            .build()
        )
        assert _payments(swap) == make, day
        direct = VanillaSwap(
            SwapType.Payer,
            100.0,
            swap.fixed_schedule(),
            0.03,
            Thirty360(Convention.BondBasis),
            swap.floating_schedule(),
            index,
            0.0,
            index.day_counter(),
        )
        assert _payments(direct) == constructor, day


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("atm/")])
def test_at_the_money_rate(name: str) -> None:
    case = _CASES[name]
    today = Date.from_ymd(24, Month.December, 2026)
    ObservableSettings().evaluation_date = today
    dates = [today, today + Period(5, TimeUnit.Years), today + Period(40, TimeUnit.Years)]
    index = Euribor6M(InterpolatedZeroCurve(dates, [0.01, 0.03, 0.05], Actual365Fixed()))
    discount = FlatForward.from_rate(today, 0.08, Actual365Fixed())
    tenor = Period(case["inputs"]["years"], TimeUnit.Years)
    single = MakeVanillaSwap(tenor, index).build()
    dual = MakeVanillaSwap(tenor, index).with_discounting_term_structure(discount).build()
    expected = case["expected"]
    tolerance.tight(single.fixed_rate(), expected["single_curve"])
    tolerance.tight(dual.fixed_rate(), expected["discount_curve"])
    tolerance.tight(dual.npv(), expected["discount_curve_npv"])


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("start/")])
def test_start_date(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    ObservableSettings().evaluation_date = Date(inputs["evaluation"])
    tenor, forward = Period(1, TimeUnit.Years), Period(inputs["forward_days"], TimeUnit.Days)
    make = MakeVanillaSwap(tenor, Euribor6M()).with_fixed_rate(0.03).with_forward_start(forward)
    make.with_floating_leg_calendar(UnitedKingdom())
    if inputs["settlement_days"] is not None:
        make.with_settlement_days(inputs["settlement_days"])
    calendar = UnitedStates(UnitedStates.Market.Settlement) if inputs["settlement_calendar"] else None
    if calendar is not None:
        make.with_settlement_calendar(calendar)
    by_keywords = make_vanilla_swap(
        tenor,
        Euribor6M(),
        0.03,
        forward,
        floating_leg_calendar=UnitedKingdom(),
        settlement_days=inputs["settlement_days"],
        settlement_calendar=calendar,
    )
    for swap in (make.build(), by_keywords):
        assert swap.start_date().serial_number() == expected["start"]
        assert swap.maturity_date().serial_number() == expected["maturity"]
        assert swap.fixed_rate() == expected["fixed_rate"]


def test_an_empty_settlement_calendar_is_none() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(3, Month.May, 2025)
    make = MakeVanillaSwap(Period(1, TimeUnit.Years), Euribor6M(), 0.03).with_settlement_days(1)
    start = make.build().start_date()
    assert make.with_settlement_calendar(EmptyCalendar()).build().start_date() == start


def test_the_cases_are_all_used() -> None:
    assert len(_CASES) == 77
    assert all(n.startswith(("payments/", "atm/", "start/")) for n in _CASES)
