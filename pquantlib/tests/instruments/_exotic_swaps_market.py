"""The market of ``migration-harness/cpp/probes/java/instruments/exotic_swaps_probe.cpp`` and its cases."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import (
    ConstantSwaptionVolatility,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/instruments/exotic/swaps")["cases"]
}
TODAY = Date.from_ymd(16, Month.September, 2015)
START = Date.from_ymd(18, Month.September, 2015)
END = Date.from_ymd(18, Month.September, 2017)
CURVE = FlatForward.from_rate(TODAY, 0.03, Actual365Fixed())
EURIBOR3 = Euribor(Period(3, TimeUnit.Months), CURVE)
EURIBOR6 = Euribor(Period(6, TimeUnit.Months), CURVE)
CMS10 = EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), CURVE)
CMS2 = EuriborSwapIsdaFixA(Period(2, TimeUnit.Years), CURVE)


class BareArguments(PricingEngineArguments):
    """Arguments that no swap knows."""

    def validate(self) -> None:
        pass


def schedule(tenor: Period, convention: BusinessDayConvention) -> Schedule:
    return Schedule.from_rule(
        START, END, tenor, TARGET(), convention, convention, DateGeneration.Forward, False
    )


def half() -> Schedule:
    return schedule(Period(6, TimeUnit.Months), BusinessDayConvention.ModifiedFollowing)


def year() -> Schedule:
    return schedule(Period(1, TimeUnit.Years), BusinessDayConvention.Following)


def volatility() -> ConstantSwaptionVolatility:
    return ConstantSwaptionVolatility(
        reference_date=TODAY,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        volatility=0.2,
        day_counter=Actual365Fixed(),
    )


def names(*prefixes: str) -> list[str]:
    return [n for n in CASES if n.startswith(prefixes)]


def refuse(name: str, call: Callable[[], object]) -> None:
    """``call`` does what the case did in C++, in the same words."""
    expected = CASES[name]
    if expected == "no error":
        call()
        return
    with pytest.raises(LibraryException) as e:
        call()
    assert str(e.value) == expected["error"]


def agree(actual: object, expected: object) -> None:
    """Numbers to the tight tolerance, dates by their serial number, everything else exactly."""
    if isinstance(actual, dict):
        assert isinstance(expected, dict)
        assert actual.keys() == expected.keys()  # pyright: ignore[reportUnknownMemberType]
        for key, value in actual.items():  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
            agree(value, expected[key])  # pyright: ignore[reportUnknownArgumentType]
    elif isinstance(actual, list):
        assert isinstance(expected, list)
        assert len(actual) == len(expected)  # pyright: ignore[reportUnknownArgumentType]
        for a, e in zip(actual, expected, strict=True):  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
            agree(a, e)  # pyright: ignore[reportUnknownArgumentType]
    elif actual is None:
        assert expected == "null"
    elif isinstance(actual, Date):
        assert actual.serial_number() == expected
    elif isinstance(actual, float):
        assert isinstance(expected, (int, float))
        tolerance.tight(actual, expected)
    else:
        assert actual == expected
