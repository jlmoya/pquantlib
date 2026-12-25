"""Inflation indexes against C++: the days a fixing covers, and when it is read and when forecast.

Reference: migration-harness/references/v143/indexes/zerofixing.json
Probe:     migration-harness/cpp/probes/v143_indexes_zerofixing/probe.cpp
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.au_cpi import AUCPI
from pquantlib.indexes.inflation.eu_hicp import EUHICP, YYEUHICP
from pquantlib.indexes.inflation.inflation_index import InflationIndex, YoYInflationIndex, ZeroInflationIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.testing.cpp_text import with_iso_dates
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = load("v143/indexes/zerofixing")
_BASE = Date.from_ymd(1, Month.January, 2024)
_INDEXES: dict[str, Callable[[], InflationIndex]] = {
    "EUHICP": EUHICP,
    "AUCPI": lambda: AUCPI(Frequency.Quarterly, False),
    "YYEUHICP": YYEUHICP,
}


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _same(call: Callable[[], Any], expected: Any, where: str) -> None:
    if isinstance(expected, dict) and "error" in expected:
        with pytest.raises(LibraryException) as e:
            call()
        assert str(e.value) == with_iso_dates(str(expected["error"])), where  # pyright: ignore[reportUnknownArgumentType]
    elif isinstance(expected, float):
        tight(call(), expected, reason=where)
    else:
        assert call() == expected, where


def _history(index: InflationIndex) -> dict[str, Any]:
    series = index.time_series()
    return {"dates": [d.serial for d in series.dates()], "values": list(series.values())}


@pytest.mark.parametrize("name", _REF["storing"])
def test_a_fixing_covers_its_whole_period(name: str) -> None:
    index, expected = _INDEXES[name](), _REF["storing"][name]
    index.clear_fixings()
    index.add_fixing(Date.from_ymd(14, Month.February, 2024), 101.5)
    index.add_fixing(Date.from_ymd(31, Month.October, 2023), 100.25)
    assert _history(index) == expected["stored"]

    def again(force: bool) -> dict[str, Any]:
        index.add_fixing(Date.from_ymd(3, Month.February, 2024), 102.5, force)
        return _history(index)

    _same(lambda: again(False), expected["again"], "again")
    _same(lambda: again(True), expected["forced"], "forced")
    index.add_fixings([Date.from_ymd(5, Month.July, 2024)], [103.0])
    assert _history(index) == expected["series"]


def test_last_fixing_date() -> None:
    zero, yoy = EUHICP(), YYEUHICP()
    zero.clear_fixings()
    yoy.clear_fixings()
    _same(zero.last_fixing_date, _REF["empty"]["zero"], "zero")
    _same(yoy.last_fixing_date, _REF["empty"]["yoy"], "yoy")
    day = Date.from_ymd(20, Month.May, 2024)
    zero.add_fixing(day, 120.0)
    yoy.add_fixing(day, 0.02)
    assert yoy.last_fixing_date().serial == _REF["yoy_last"]
    assert YoYInflationIndex.from_underlying(zero).last_fixing_date().serial == _REF["ratio_last"]


def _curve(name: str, today: Date, frequency: Frequency) -> InterpolatedZeroInflationCurve | None:
    if name == "none":
        return None
    nodes = {
        "curve": ([_BASE, _BASE + _months(6), _BASE + _months(24)], [0.021, 0.023, 0.026]),
        "collapse": ([_BASE, _BASE + _months(24)], [-1.5, 0.026]),
    }
    return InterpolatedZeroInflationCurve(today, *nodes[name], frequency, Actual365Fixed())


@pytest.mark.parametrize(
    "case",
    _REF["reading"],
    ids=lambda c: f"{c['index']}-{Date(c['today'])}{'-gaps' * c['gaps']}-{c['curve']}",
)
def test_history_or_forecast(case: dict[str, Any]) -> None:
    today = Date(case["today"])
    ObservableSettings().evaluation_date = today
    index = EUHICP() if case["index"] == "HICP" else AUCPI(Frequency.Quarterly, False)
    assert isinstance(index, ZeroInflationIndex)
    index.clear_fixings()
    missing = [Date.from_ymd(1, Month.October, 2023), _BASE, Date.from_ymd(1, Month.March, 2024)]
    for m in range(24):
        d = Date.from_ymd(1, Month.January, 2023) + _months(m)
        if m % (12 // int(index.frequency())) == 0 and not (case["gaps"] and d in missing):
            index.add_fixing(d + 10, 110.0 + 0.375 * m + (90.0 if d > today else 0.0))
    linked = index.clone(_curve(case["curve"], today, index.frequency()))

    assert linked.last_fixing_date().serial == case["last"]
    for row in case["rows"]:
        d = Date(row["date"])
        assert linked.needs_forecast(d) == row["needs_forecast"], str(d)
        if row["past"] is None:  # C++ returns its null value
            with pytest.raises(LibraryException, match=r"^Missing "):
                linked.past_fixing(d)
        else:
            assert linked.past_fixing(d) == row["past"], str(d)
        _same(lambda d=d: linked.fixing(d), row["fixing"], str(d))
