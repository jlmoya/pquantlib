"""Fixing history and notification transitions in QuantLib v1.44.1."""

from __future__ import annotations

from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_series import TimeSeries

_FRIDAY = Date.from_ymd(3, Month.January, 2025)


def test_imported_missing_entry_can_be_filled_without_overwrite() -> None:
    monday = _FRIDAY + 3
    source = TimeSeries[float]()
    source[_FRIDAY] = 0.02
    source.find(monday)
    index = Euribor6M()
    index.add_fixings_from_time_series(source, force_overwrite=True)
    source[_FRIDAY] = 0.11
    assert index.past_fixing(_FRIDAY) == 0.02
    assert index.time_series().last_date() == monday
    assert not index.has_historical_fixing(monday)
    assert index.past_fixing(monday) is None
    index.add_fixing(monday, 0.03)
    assert index.past_fixing(monday) == 0.03


def test_numeric_null_can_be_filled_without_overwrite() -> None:
    tuesday = _FRIDAY + 4
    index = Euribor6M()
    index.add_fixing(tuesday, float.fromhex("0x1.fffffep+127"))
    assert not index.has_historical_fixing(tuesday)
    assert index.past_fixing(tuesday) is None
    index.add_fixing(tuesday, 0.03)
    assert index.past_fixing(tuesday) == 0.03
