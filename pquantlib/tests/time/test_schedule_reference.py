"""Dates and regular periods of rule-based schedules, compared with C++.

Reference: migration-harness/references/java/time/schedule.json
Probe:     migration-harness/cpp/probes/java/time/schedule_probe.cpp
"""

from __future__ import annotations

from typing import Any

from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing.reference_reader import load
from pquantlib.time import date_parser
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import iso_date


def _date(text: str) -> Date:
    return date_parser.parse_iso(text) if text else Date()


def _schedule(inputs: dict[str, Any]) -> Schedule:
    convention = (
        BusinessDayConvention.ModifiedFollowing if inputs["adjusted"] else BusinessDayConvention.Unadjusted
    )
    return Schedule.from_rule(
        _date(inputs["effective"]),
        _date(inputs["termination"]),
        Period(inputs["tenor"], TimeUnit[inputs["unit"]]),
        TARGET(),
        convention,
        convention,
        DateGeneration[inputs["rule"]],
        inputs["endOfMonth"],
        _date(inputs["first"]),
        _date(inputs["nextToLast"]),
    )


def test_dates_and_regular_periods() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.January, 2018)
    failures: list[str] = []
    for case in load("java/time/schedule")["cases"]:
        inputs, expected = case["inputs"], case["expected"]
        cpp = "error" if "error" in expected else f"{expected['dates']} {expected['regular']}"
        try:
            schedule = _schedule(inputs)
            dates = " ".join(iso_date(d) for d in schedule.dates)
            actual = f"{dates} {''.join('1' if r else '0' for r in schedule.is_regular)}"
        except LibraryException:
            actual = "error"
        if actual != cpp:
            failures.append(f"{case['name']} {inputs}\n  port: {actual}\n  C++:  {cpp} {expected.get('error', '')}")
    assert not failures, f"{len(failures)} differences\n" + "\n".join(failures)
