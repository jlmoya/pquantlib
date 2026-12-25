"""When a year-on-year inflation index reads its history and when it forecasts, against C++ v1.43.

The evaluation date is 10 April 2024 and the index has a lag of one month: a fixing before
March 2024 must be stored, the one of March is forecast if it is missing, and later ones are
always forecast. The values stored for April are far off, to show that nobody reads them.

Reference: migration-harness/references/v143/indexes/yoyfixing.json
Probe:     migration-harness/cpp/probes/v143_indexes_yoyfixing/probe.cpp
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.inflation.cpi import InterpolationType, lagged_yoy_rate
from pquantlib.indexes.inflation.eu_hicp import EUHICP, YYEUHICP
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import (
    InterpolatedYoYInflationCurve,
)
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/indexes/yoyfixing")
_TODAY = Date.from_ymd(10, Month.April, 2024)
_MARCH = Date.from_ymd(1, Month.March, 2024)
_APRIL = Date.from_ymd(1, Month.April, 2024)

_INDEXES: dict[str, Callable[[object | None], YoYInflationIndex]] = {
    "quoted": lambda ts: YYEUHICP(ts=ts),
    "quoted_interpolated": lambda ts: YYEUHICP(interpolated=True, ts=ts),
    "ratio": lambda ts: YoYInflationIndex.from_underlying(EUHICP(), ts=ts),
    "ratio_interpolated": lambda ts: YoYInflationIndex.from_underlying(
        EUHICP(), interpolated=True, ts=ts
    ),
}
_CASES = [
    pytest.param(history, key, row, id=f"{history}-{key}-{Date(row['date'])}")
    for history in ("without_march", "with_march")
    for key, rows in _REF[history].items()
    for row in rows
]


@pytest.fixture(autouse=True)
def _market() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY
    IndexManager().clear_histories()
    yield
    IndexManager().clear_histories()
    ObservableSettings().evaluation_date = None


def _store_fixings(history: str) -> None:
    months = [Date(s) for s in _REF["fixing_months"]]
    EUHICP().add_fixings(months, _REF["fixing_levels"])
    YYEUHICP().add_fixings(months, _REF["fixing_rates"])
    EUHICP().add_fixing(_APRIL, 200.0)
    YYEUHICP().add_fixing(_APRIL, 1.0)
    if history == "with_march":
        EUHICP().add_fixing(_MARCH, _REF["march_level"])
        YYEUHICP().add_fixing(_MARCH, _REF["march_rate"])


def _curve() -> InterpolatedYoYInflationCurve:
    return InterpolatedYoYInflationCurve(
        reference_date=_TODAY,
        dates=[Date(s) for s in _REF["curve_dates"]],
        rates=_REF["curve_rates"],
        frequency=Frequency.Monthly,
        day_counter=Thirty360(Thirty360Convention.BondBasis),
    )


def _check(got: Callable[[], float], want: float | str) -> None:
    if isinstance(want, str):
        # the port prints dates differently, so the message is compared up to the date
        with pytest.raises(LibraryException, match=want.partition(" for ")[0]):
            got()
    else:
        tolerance.tight(got(), want)


def test_reference_covers_every_index() -> None:
    assert set(_REF["with_march"]) == set(_REF["without_march"]) == set(_INDEXES)


@pytest.mark.parametrize(("history", "key", "row"), _CASES)
def test_yoy_fixing_matches_cpp(history: str, key: str, row: dict[str, Any]) -> None:
    _store_fixings(history)
    linked = _INDEXES[key](_curve())
    unlinked = _INDEXES[key](None)
    d = Date(row["date"])
    assert linked.needs_forecast(d) is row["needs_forecast"]
    _check(lambda: linked.fixing(d), row["fixing"])
    _check(lambda: unlinked.fixing(d), row["fixing_without_curve"])
    lag = Period(2, TimeUnit.Months)
    for name, interpolation in (
        ("lagged_as_index", InterpolationType.AsIndex),
        ("lagged_flat", InterpolationType.Flat),
        ("lagged_linear", InterpolationType.Linear),
    ):
        _check(lambda i=interpolation: lagged_yoy_rate(linked, d, lag, i), row[name])


@pytest.mark.parametrize("key", _INDEXES)
def test_clone_reads_the_same_history_on_another_curve(key: str) -> None:
    _store_fixings("with_march")
    want = _REF["clones"][key]
    index = _INDEXES[key](None)
    clone = index.clone(_curve())
    assert clone.name() == want["name"]
    with pytest.warns(DeprecationWarning, match="Indexes no longer interpolate"):
        assert clone.interpolated() is want["interpolated"]  # pyright: ignore[reportDeprecated]
    assert clone.ratio() is want["ratio"]
    assert clone.underlying_index() is index.underlying_index()
    assert index.yoy_inflation_term_structure() is None
    tolerance.tight(clone.fixing(Date(_REF["clones"]["date"])), want["past"])
    tolerance.tight(clone.fixing(_APRIL), want["forecast"])
