"""Fixing history and notification transitions in QuantLib v1.44.1."""

from __future__ import annotations

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.lazy_object import LazyObject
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


class _Counter:
    count = 0

    def update(self) -> None:
        self.count += 1


def test_rejection_records_a_null_date_before_notification() -> None:
    index = Euribor6M()
    counter = _Counter()
    index.register_with(counter)
    index.add_fixing(_FRIDAY, 0.0123456789)
    saturday = _FRIDAY + 1
    with pytest.raises(LibraryException) as error:
        index.add_fixing(saturday, 0.01)
    assert str(error.value) == "At least one invalid fixing provided: Saturday January 4th, 2025, 0.01"
    assert counter.count == 2
    assert not index.has_historical_fixing(saturday)
    history = index.time_series()
    assert history.size() == 2
    assert history.last_date() == saturday
    assert history[saturday] is None
    assert history[_FRIDAY] == 0.0123456789


def test_duplicate_reports_the_existing_rate_at_stream_precision() -> None:
    index = Euribor6M()
    index.add_fixing(_FRIDAY, 0.0123456789)
    counter = _Counter()
    index.register_with(counter)
    with pytest.raises(LibraryException) as error:
        index.add_fixing(_FRIDAY, 0.05)
    assert str(error.value) == (
        "At least one duplicated fixing provided: January 3rd, 2025, 0.05 "
        "while 0.0123457 value is already present"
    )
    assert counter.count == 1
    assert index.past_fixing(_FRIDAY) == 0.0123456789


def test_histories_keep_first_spelling_in_case_insensitive_order() -> None:
    manager = IndexManager()
    index = Euribor6M()
    index.add_fixing(_FRIDAY, 0.02)
    manager.add_fixing(index.name().lower(), _FRIDAY, 0.03, force_overwrite=True)
    manager.add_fixing("alpha", _FRIDAY, 0.04)
    assert manager.histories() == ["alpha", "Euribor6M Actual/360"]
    assert index.past_fixing(_FRIDAY) == 0.03
    manager.clear_history(index.name().lower())
    manager.add_fixing(index.name().lower(), _FRIDAY, 0.05)
    assert manager.histories() == ["alpha", "euribor6m actual/360"]


def test_shared_history_notifies_only_the_exact_spelling() -> None:
    index = Euribor6M()
    manager = IndexManager()
    alternate = index.name().lower()
    index.add_fixing(_FRIDAY, 0.02)
    original, other = _Counter(), _Counter()
    index.register_with(original)
    manager.notifier(alternate).register_with(other)
    manager.add_fixing(alternate, _FRIDAY, 0.03, force_overwrite=True)
    assert index.past_fixing(_FRIDAY) == 0.03
    assert (original.count, other.count) == (0, 1)
    manager.clear_histories()
    assert (original.count, other.count) == (1, 1)
    assert not index.has_historical_fixing(_FRIDAY)


def test_writing_a_local_series_does_not_change_index_or_cached_fixing() -> None:
    index = Euribor6M()
    index.add_fixing(_FRIDAY, 0.01)

    class CachedFixing(LazyObject):
        rate: float | None = None
        calculations = 0

        def _perform_calculations(self) -> None:
            self.calculations += 1
            self.rate = index.past_fixing(_FRIDAY)

    cache = CachedFixing()
    index.register_with(cache)
    cache.calculate()
    local = index.time_series()
    local[_FRIDAY] = 0.09
    assert local[_FRIDAY] == 0.09
    cache.calculate()
    assert (cache.calculations, cache.rate, index.past_fixing(_FRIDAY)) == (1, 0.01, 0.01)
    index.add_fixing(_FRIDAY, 0.02, force_overwrite=True)
    cache.calculate()
    assert (cache.calculations, cache.rate, index.past_fixing(_FRIDAY)) == (2, 0.02, 0.02)


def test_history_input_and_output_do_not_alias_managed_fixings() -> None:
    manager = IndexManager()
    index = Euribor6M()
    source = TimeSeries[float]()
    source[_FRIDAY] = 0.01
    manager.set_history(index.name(), source)
    source[_FRIDAY] = 0.09
    assert index.past_fixing(_FRIDAY) == 0.01
    local = manager.get_history(index.name())
    local.find(_FRIDAY + 3)
    assert local.size() == 2
    assert index.time_series().size() == 1
