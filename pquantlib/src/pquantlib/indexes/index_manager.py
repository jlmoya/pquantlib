"""IndexManager — singleton repository of historical fixings.

QuantLib v1.44.1 indexes/indexmanager.hpp:49-61 and indexmanager.cpp:44-70
share histories across case variants but notify only the exact name.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import cast

from pquantlib import qassert
from pquantlib.math.closeness import close
from pquantlib.patterns.observer import Observable
from pquantlib.patterns.singleton import Singleton
from pquantlib.time.date import Date
from pquantlib.time.time_series import TimeSeries

# QuantLib v1.44.1, utilities/null.hpp:37-40. TimeSeries.find represents this value as None.
_NULL_REAL = float.fromhex("0x1.fffffep+127")


def _fold(name: str) -> str:
    # C++ compares uppercased bytes, leaving non-ASCII bytes alone.
    return name.upper() if name.isascii() else name.encode().upper().decode()


class _HistoryKey(str):
    """The folded lookup key keeps the spelling of the first insertion."""

    spelling: str

    def __new__(cls, name: str) -> _HistoryKey:
        key = super().__new__(cls, _fold(name))
        key.spelling = name
        return key


class _HistoryView(TimeSeries[float]):
    """Read the live const series, detaching on a local edit (v1.44.1 index.hpp:70-75)."""

    def __init__(self, source: TimeSeries[float] | None = None) -> None:
        self._values = source._values if source is not None else {}
        self._shared = source is not None

    def _detach(self) -> None:
        if self._shared:
            self._values = self._values.copy()
            self._shared = False

    def __setitem__(self, d: Date, value: float) -> None:
        self._detach()
        super().__setitem__(d, value)

    def find(self, d: Date) -> tuple[Date, float]:
        if d not in self:
            self._detach()
        return super().find(d)


class IndexManager(Singleton):
    """Global repository for past index fixings (singleton; case-insensitive names)."""

    def __init__(self) -> None:
        super().__init__()
        self._data: dict[str, TimeSeries[float]] = {}
        self._notifiers: dict[str, Observable] = {}

    def has_history(self, name: str) -> bool:
        return _fold(name) in self._data

    def get_history(self, name: str) -> TimeSeries[float]:
        return _HistoryView(self._history(name))

    def get_fixing(self, name: str, date: Date) -> float | None:
        """Read a single entry without allocating a writable series view."""
        return self._history(name)[date]

    def _history(self, name: str) -> TimeSeries[float]:
        history = self._data.get(_fold(name))
        if history is None:
            history = TimeSeries[float]()
            self._data[_HistoryKey(name)] = history
        return history

    def notifier(self, name: str) -> Observable:
        """Who is notified when the fixings of ``name`` change.

        # C++ parity: ``IndexManager::notifier`` (indexmanager.cpp:44-51).
        """
        return self._notifiers.setdefault(name, Observable())

    def set_history(self, name: str, history: TimeSeries[float]) -> None:
        # setHistory takes its argument by value before notifying (v1.44.1 indexmanager.cpp:32-35).
        replacement = TimeSeries[float]()
        for day, value in history.items():
            replacement[day] = cast("float", None) if value == _NULL_REAL else value
        self.notifier(name).notify_observers()
        self._data[_HistoryKey(name)] = replacement

    def clear_history(self, name: str) -> None:
        self.notifier(name).notify_observers()
        self._data.pop(_fold(name), None)

    def clear_histories(self) -> None:
        for name in self.histories():
            self.notifier(name).notify_observers()
        self._data.clear()

    def histories(self) -> list[str]:
        return [cast("_HistoryKey", key).spelling for key in sorted(self._data)]

    def has_historical_fixing(self, name: str, fixing_date: Date) -> bool:
        history = self._data.get(_fold(name))
        return history is not None and history[fixing_date] is not None

    def add_fixing(
        self,
        name: str,
        fixing_date: Date,
        fixing: float,
        force_overwrite: bool = False,
    ) -> None:
        """Mirror C++ ``IndexManager::addFixing`` — a one-element ``add_fixings``."""
        self.add_fixings(name, [fixing_date], [fixing], force_overwrite)

    def add_fixings(
        self,
        name: str,
        dates: Iterable[Date],
        values: Iterable[float | None],
        force_overwrite: bool = False,
        is_valid_fixing_date: Callable[[Date], bool] | None = None,
    ) -> None:
        """Mirror C++ ``IndexManager::addFixings``.

        Every acceptable fixing is stored first and the rejections are reported
        afterwards, exactly as in C++: the two ``QL_REQUIRE``s sit *after* the
        loop, so a batch with one bad entry still commits the good ones before
        raising. Only the *last* offender of each kind is named — C++ keeps
        overwriting its single slot as it scans.

        A fixing that repeats a stored value is accepted silently, and the
        comparison is ``close()`` rather than ``==`` — a round-tripped double
        must not count as a conflict.
        """
        history = self._history(name)
        invalid: tuple[Date, float] | None = None
        duplicated: tuple[Date, float] | None = None
        for d, value in zip(dates, values, strict=True):
            v = _NULL_REAL if value is None else value
            if is_valid_fixing_date is not None and not is_valid_fixing_date(d):
                # The non-const lookup precedes rejection (v1.44.1 indexmanager.hpp:83-86).
                history.find(d)
                invalid = (d, v)
                continue
            current = history[d]
            if force_overwrite or current is None:
                history[d] = cast("float", None) if v == _NULL_REAL else v
            elif not close(current, v):
                duplicated = (d, v)
        self.notifier(name).notify_observers()
        if invalid is not None:
            qassert.fail(
                f"At least one invalid fixing provided: "
                f"{invalid[0].weekday().name} {invalid[0]}, {invalid[1]:g}",
            )
        if duplicated is not None:
            qassert.fail(
                f"At least one duplicated fixing provided: "
                f"{duplicated[0]}, {duplicated[1]:g} while {history[duplicated[0]]:g} "
                f"value is already present",
            )
