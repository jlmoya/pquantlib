"""Futures and ECB dates, schedules, Actual/Actual and time grids: what they refuse and their corner cases, as C++."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Sequence
from enum import IntEnum
from typing import Any

import pytest

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.asx import ASX
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.joint_calendar import JointCalendar, JointCalendarRule
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.ecb import ECB
from pquantlib.time.frequency import Frequency
from pquantlib.time.imm import IMM
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_series import TimeSeries
from pquantlib.time.time_unit import TimeUnit
from pquantlib.time.weekday import Weekday

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/time/time/messages")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_END = Date.from_ymd(18, Month.September, 2019)
_LAST_ECB = max(ECB.known_dates())
_FOLLOWING = BusinessDayConvention.Following
_UNADJUSTED = BusinessDayConvention.Unadjusted


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


def _same(actual: Any, expected: Any) -> None:
    if expected is None:
        assert not math.isfinite(actual)
    elif isinstance(expected, float):
        tolerance.tight(actual, expected)
    elif isinstance(expected, list):
        for a, e in zip(actual, expected, strict=True):  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
            _same(a, e)
    else:
        assert actual == expected


def _check(name: str, action: Callable[[], Any]) -> None:
    expected = _CASES[name]
    if "message" in expected:
        with pytest.raises(LibraryException, match=re.escape(expected["message"]) + "$"):
            action()
    else:
        _same(action(), expected["value"])


_DATES: dict[str, Callable[[], Any]] = {
    "IMM next date": lambda: IMM.next_date(Date()).serial_number(),
    "IMM next code": lambda: IMM.next_code(Date(), False),
    "IMM date": lambda: IMM.date("X5", Date()).serial_number(),
    "IMM code of another date": lambda: IMM.code(_TODAY + 1),
    "ASX next date": lambda: ASX.next_date(Date()).serial_number(),
    "ASX next code": lambda: ASX.next_code(Date(), False),
    "ASX date": lambda: ASX.date("X5", Date()).serial_number(),
    "ASX code of another date": lambda: ASX.code(_TODAY + 1),
    "ECB next date": lambda: ECB.next_date(Date()).serial_number(),
    "ECB next dates": lambda: len(ECB.next_dates(Date())),
    "ECB next code": lambda: ECB.next_code(Date()),
    "ECB date": lambda: ECB.date("NOV15", Date()).serial_number(),
    "ECB code": lambda: ECB.code(_TODAY),
    "ECB code of the last date": lambda: ECB.code(_LAST_ECB),
    "ECB code of another date": lambda: ECB.code(_TODAY + 1),
    "ECB code after the last date": lambda: ECB.code(_LAST_ECB + 1),
    "ECB code of the first date of all": lambda: ECB.code(Date.min_date()),
    "ECB dates after the last date": lambda: len(ECB.next_dates(_LAST_ECB)),
}


@pytest.mark.parametrize("name", _DATES)
def test_dates_of_futures_and_of_the_ecb(name: str) -> None:
    _check(name, _DATES[name])


@pytest.mark.parametrize("code", ["x5", "A5", "X", "X55", "Xx", "\u00b2"])
def test_codes_of_futures(code: str) -> None:
    _check("IMM code " + code, lambda: IMM.date(code).serial_number())
    _check("ASX code " + code, lambda: ASX.date(code).serial_number())


@pytest.mark.parametrize("code", ["X\u00b2", "X\u0665", "\u00df5"])
def test_codes_of_futures_with_other_letters_and_digits(code: str) -> None:
    for text, action in (("IMM", IMM.date), ("ASX", ASX.date)):
        with pytest.raises(LibraryException, match=f"{code} is not a valid {text} code"):
            action(code)


@pytest.mark.parametrize("code", ["nov15", "NOV1", "NOX15", "NOV1X", "DEC99"])
def test_codes_of_the_ecb(code: str) -> None:
    _check("ECB code " + code, lambda: ECB.date(code).serial_number())
    _check("ECB code after " + code, lambda: ECB.next_code(code))


@pytest.mark.parametrize("code", ["NOV1\u00b2", "\u017fep15"])
def test_codes_of_the_ecb_with_other_letters_and_digits(code: str) -> None:
    for action in (ECB.date, ECB.next_code):
        with pytest.raises(LibraryException, match=f"{code} is not a valid ECB code"):
            action(code)


def _serials(schedule: Schedule) -> list[int]:
    return [d.serial_number() for d in schedule.dates]


@pytest.mark.parametrize("rule", list(DateGeneration))
def test_schedules_of_a_rule(rule: DateGeneration) -> None:
    six_months = Period(6, TimeUnit.Months)

    def check(what: str, tenor: Period, end_of_month: bool, first: Date, last: Date) -> None:
        _check(
            f"schedule, {rule.name}, {what}",
            lambda: _serials(
                Schedule.from_rule(
                    _TODAY, _END, tenor, TARGET(), _FOLLOWING, _FOLLOWING, rule, end_of_month, first, last
                )
            ),
        )

    none = Date()
    check("plain", six_months, False, none, none)
    check("end of month", six_months, True, none, none)
    check("first date", six_months, False, Date.from_ymd(16, Month.December, 2015), none)
    check("other first date", six_months, False, Date.from_ymd(17, Month.December, 2015), none)
    check("first date too late", six_months, False, _END + 1, none)
    check("next to last date", six_months, False, none, Date.from_ymd(19, Month.June, 2019))
    check("other next to last date", six_months, False, none, Date.from_ymd(20, Month.June, 2019))
    check("next to last date too early", six_months, False, none, _TODAY - 1)
    check("no tenor", Period(0, TimeUnit.Months), False, none, none)
    check("negative tenor", Period(-6, TimeUnit.Months), False, none, none)


_SATURDAY = Date.from_ymd(19, Month.September, 2015)


@pytest.mark.parametrize(
    ("name", "start", "end", "rule"),
    [
        ("one date left", _SATURDAY, _SATURDAY + 1, DateGeneration.Backward),
        ("one date left, forward", _SATURDAY, _SATURDAY + 1, DateGeneration.Forward),
        ("no end", _TODAY, Date(), DateGeneration.Forward),
        ("no start", Date(), _END, DateGeneration.Forward),
        ("end before start", _END, _TODAY, DateGeneration.Forward),
    ],
)
def test_refused_schedules(name: str, start: Date, end: Date, rule: DateGeneration) -> None:
    year = Period(1, TimeUnit.Years)
    _check(
        "schedule, " + name,
        lambda: Schedule.from_rule(start, end, year, TARGET(), _FOLLOWING, _FOLLOWING, rule, False),
    )


_FOUR = [_TODAY, _TODAY + 100, _TODAY + 200, _TODAY + 300]


def test_schedules_of_dates() -> None:
    _check("dates, two flags", lambda: Schedule(_FOUR, is_regular=[True, True]))
    _check("no dates, one flag", lambda: Schedule([], is_regular=[True]))
    plain = Schedule(_FOUR)
    _check("next date of today", lambda: plain.next_date(Date()).serial_number())
    _check("previous date of today", lambda: plain.previous_date(Date()).serial_number())


@pytest.mark.parametrize("kind", ["plain", "flagged"])
@pytest.mark.parametrize("days", [-1, 0, 100, 150, 299, 300, 301])
def test_truncated_schedules(kind: str, days: int) -> None:
    schedule = Schedule(_FOUR, is_regular=[False, True, True] if kind == "flagged" else [])

    def parts(s: Schedule) -> list[Any]:
        flags = list(s.is_regular) if s.has_is_regular() else []
        return [_serials(s), flags, s.has_termination_date_business_day_convention()]

    _check(f"{kind} after {days}", lambda: parts(schedule.after(_TODAY + days)))
    _check(f"{kind} until {days}", lambda: parts(schedule.until(_TODAY + days)))


def test_actual_actual_with_a_reference_period() -> None:
    isma = ActualActual(Convention.ISMA)
    _check("ISMA, no reference period", lambda: isma.year_fraction(_TODAY, _TODAY + 100, _TODAY, _TODAY))
    _check(
        "ISMA, reference period inside",
        lambda: isma.year_fraction(_TODAY, _TODAY + 400, _TODAY + 100, _TODAY + 300),
    )


def _isma(dates: Sequence[Date], tenor: Period) -> ActualActual:
    return ActualActual(
        Convention.ISMA,
        Schedule(
            dates,
            convention=_UNADJUSTED,
            termination_date_convention=_UNADJUSTED,
            tenor=tenor,
            rule=DateGeneration.Backward,
            end_of_month=False,
            is_regular=[True] * (len(dates) - 1),
        ),
    )


@pytest.mark.parametrize("years", [1, 2, 3, 5])
def test_actual_actual_with_long_periods(years: int) -> None:
    dates = [_TODAY + Period(i * years, TimeUnit.Years) for i in range(3)]
    isma = _isma(dates, Period(years, TimeUnit.Years))
    _check(f"ISMA, periods of {years} years", lambda: isma.year_fraction(_TODAY + 10, _TODAY + 500))
    _check(
        f"ISMA, outside of periods of {years} years", lambda: isma.year_fraction(_TODAY - 10, _TODAY + 500)
    )


def test_actual_actual_with_dates_not_sorted() -> None:
    isma = _isma([_TODAY, _TODAY + 300, _TODAY + 200, _TODAY + 400], Period(3, TimeUnit.Months))
    _check("ISMA, dates not sorted", lambda: isma.year_fraction(_TODAY + 10, _TODAY + 390))


_TIMES: dict[str, list[float]] = {
    "none": [],
    "zero": [0.0],
    "negative": [1.0, -0.5],
    "one": [2.0],
    "three": [2.0, 0.5, 1.1],
    "with zero": [0.0, 1.0, 1.0, 3.0],
}


def _check_grid(name: str, make: Callable[[], TimeGrid]) -> None:
    expected = _CASES[name]
    if "message" in expected:
        _check(name, make)
        return
    grid = make()
    value = expected["value"]
    _same(list(grid), value["times"])
    _same([grid.dt(i) for i in range(len(grid) - 1)], value["dt"])
    _same(list(grid.mandatory_times), value["mandatory"])


@pytest.mark.parametrize("name", _TIMES)
def test_time_grids(name: str) -> None:
    times = _TIMES[name]
    _check_grid("grid, " + name, lambda: TimeGrid.with_mandatory(times))
    for steps in (0, 1, 7):
        _check_grid(
            f"grid, {name}, {steps} steps", lambda steps=steps: TimeGrid.with_mandatory_and_steps(times, steps)
        )


def test_regular_time_grids() -> None:
    _check_grid("regular grid, no time", lambda: TimeGrid.regular(0.0, 5))
    _check_grid("regular grid", lambda: TimeGrid.regular(2.0, 5))
    _check_grid("regular grid, no steps", lambda: TimeGrid.regular(2.0, 0))


@pytest.mark.parametrize("frequency", list(Frequency))
def test_frequency_text(frequency: Frequency) -> None:
    text = _CASES[f"frequency {int(frequency)}"]["value"]
    assert str(frequency) == text
    assert f"{frequency}" == text


@pytest.mark.parametrize(
    ("name", "enum"), [("rules", DateGeneration), ("units", TimeUnit), ("weekdays", Weekday), ("months", Month)]
)
def test_enum_text(name: str, enum: type[IntEnum]) -> None:
    assert [str(e) for e in enum] == _CASES[name]["value"]
    assert [f"{e}" for e in enum] == _CASES[name]["value"]


def test_empty_series() -> None:
    series: TimeSeries[float] = TimeSeries()
    _check("first date of an empty series", series.first_date)
    _check("last date of an empty series", series.last_date)


def test_joint_calendar() -> None:
    joint = JointCalendar(
        [TARGET(), UnitedStates(UnitedStates.Market.Settlement)], rule=JointCalendarRule.JoinBusinessDays
    )
    _check("joint calendar", joint.name)
