"""Which calendars change when a holiday is added to one of them.

Reference: ``migration-harness/cpp/probes/java/time/shared_holidays_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.testing.reference_reader import load
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.calendars.bespoke_calendar import BespokeCalendar
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from tests.outcomes import outcome
from tests.time.calendars.test_v143_calendar_markets import CASES as _MARKETS

_CALENDARS: Final[dict[str, Callable[[], Calendar]]] = {
    **_MARKETS,
    "weekends_only": WeekendsOnly,
    "null": NullCalendar,
    "bespoke": lambda: BespokeCalendar("bespoke"),
    "joint": lambda: JointCalendar([TARGET(), UnitedStates(UnitedStates.Market.NYSE)]),
}
_CASES: Final[dict[str, Any]] = {c["name"]: c for c in load("java/time/shared/holidays")["cases"]}


def test_every_calendar_has_a_case() -> None:
    assert _CALENDARS.keys() | {"no calendar"} == _CASES.keys()


@pytest.mark.parametrize("name", _CALENDARS)
def test_added_holidays(name: str) -> None:
    case = _CASES[name]
    day = Date(case["inputs"]["day"])
    changed = _CALENDARS[name]()
    changed.add_holiday(day)
    seen = {
        "itself": changed.is_holiday(day),
        "closed": sorted(other for other, calendar in _CALENDARS.items() if calendar().is_holiday(day)),
        "added": len(changed.added_holidays),
        "added to a new one": len(_CALENDARS[name]().added_holidays),
    }
    expected = case["expected"]
    assert seen == {**expected["added"], "closed": sorted(expected["added"]["closed"])}

    _CALENDARS[name]().remove_holiday(day)
    assert changed.is_business_day(day) == expected["open again"]
    changed.reset_added_and_removed_holidays()
    assert changed.is_business_day(day) == expected["open after a reset"]


def test_no_calendar() -> None:
    case, none = _CASES["no calendar"], EmptyCalendar()
    day = Date(case["inputs"]["day"])
    assert {
        "add": outcome(lambda: none.add_holiday(day)),
        "remove": outcome(lambda: none.remove_holiday(day)),
        "added": outcome(lambda: none.added_holidays),
        "removed": outcome(lambda: none.removed_holidays),
        "business day": outcome(lambda: none.is_business_day(day)),
    } == case["expected"]


def test_retained_holiday_views_follow_shared_changes() -> None:
    calendar, other = TARGET(), TARGET()
    added, removed = calendar.added_holidays, calendar.removed_holidays
    friday, saturday = Date(45660), Date(45661)
    assert not added
    assert not removed
    assert not hasattr(added, "add")
    assert not hasattr(removed, "clear")
    try:
        other.add_holiday(friday)
        other.remove_holiday(saturday)
        assert added == {friday}
        assert removed == {saturday}
        assert added.union(removed) == {friday, saturday}
        assert added.issuperset([friday])
        assert removed.issubset([saturday])
        assert not added.intersection(removed)
        assert added.symmetric_difference(removed) == {friday, saturday}
        other.remove_holiday(friday)
        other.add_holiday(saturday)
        assert not added
        assert not removed
        other.add_holiday(friday)
        other.remove_holiday(saturday)
        assert friday in added
        assert saturday in removed
    finally:
        other.reset_added_and_removed_holidays()
    assert not added
    assert not removed
