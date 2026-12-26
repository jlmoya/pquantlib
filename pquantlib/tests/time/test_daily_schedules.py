"""Schedules with a tenor in days over many years, and how the null calendar counts days, compared with C++.

Reference: migration-harness/references/java/time/daily/schedules.json
Probe:     migration-harness/cpp/probes/java/time/daily_schedules_probe.cpp
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_START = Date.from_ymd(16, Month.September, 2015)
_END = Date.from_ymd(17, Month.September, 2045)
_CASES: list[dict[str, Any]] = load("java/time/daily/schedules")["cases"]
_SCHEDULES = [c for c in _CASES if "rule" in c["inputs"]]
_ADVANCES = [c for c in _CASES if "holidays" in c["inputs"]]


def _schedule(inputs: dict[str, Any]) -> Schedule:
    convention = BusinessDayConvention.Following if inputs["adjusted"] else BusinessDayConvention.Unadjusted
    return Schedule.from_rule(
        _START,
        _END,
        Period(inputs["days"], TimeUnit.Days),
        TARGET(),
        convention,
        convention,
        DateGeneration[inputs["rule"]],
        False,
    )


@pytest.mark.parametrize("case", _SCHEDULES, ids=[c["name"] for c in _SCHEDULES])
def test_schedule(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    asked = 0

    def is_business_day(self: NullCalendar, d: Date) -> bool:
        nonlocal asked
        asked += 1
        # A walk from the start to each of the dates looks at some millions of days.
        assert asked <= 100_000
        return True

    monkeypatch.setattr(NullCalendar, "_is_business_day", is_business_day)
    schedule = _schedule(case["inputs"])
    checksum = 0
    for d in schedule.dates:
        checksum = (checksum * 31 + d.serial) % 1_000_000_007
    assert {
        "size": len(schedule),
        "second": schedule.date(1).serial,
        "last but one": schedule.date(len(schedule) - 2).serial,
        "checksum": checksum,
        "irregular": schedule.is_regular.count(False),
    } == case["expected"]


@pytest.mark.parametrize("case", _ADVANCES, ids=[c["name"] for c in _ADVANCES])
def test_null_calendar(case: dict[str, Any]) -> None:
    calendar = NullCalendar()
    if case["inputs"]["holidays"]:
        calendar.add_holiday(_START + 3)
        calendar.add_holiday(_START - 3)
    try:
        actual: int | str = calendar.advance(_START, case["inputs"]["days"], TimeUnit.Days).serial
    except LibraryException as e:
        actual = str(e)
    assert actual == case["expected"]


def test_null_date() -> None:
    with pytest.raises(LibraryException, match="null date"):
        NullCalendar().advance(Date(), 400, TimeUnit.Days)
