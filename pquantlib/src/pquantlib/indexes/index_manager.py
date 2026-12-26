"""IndexManager — singleton repository of historical fixings.

# C++ parity: ql/indexes/indexmanager.hpp + ql/indexes/indexmanager.cpp

C++ uses Singleton<IndexManager> with a custom case-insensitive comparator.
Python uses pquantlib.patterns.Singleton + name.lower() normalization for
the same effect.

Every index registers with the :meth:`IndexManager.notifier` of its name, so a new fixing reaches all indexes of
that name. C++ looks the notifiers up by exact name and the fixings without regard to case; here both ignore case,
since the indexes that share the fixings are the ones that have to hear of a new one.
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


class IndexManager(Singleton):
    """Global repository for past index fixings (singleton; case-insensitive names)."""

    def __init__(self) -> None:
        super().__init__()
        self._data: dict[str, TimeSeries[float]] = {}
        self._notifiers: dict[str, Observable] = {}

    @staticmethod
    def _norm(name: str) -> str:
        return name.lower()

    def has_history(self, name: str) -> bool:
        return self._norm(name) in self._data

    def get_history(self, name: str) -> TimeSeries[float]:
        key = self._norm(name)
        if key not in self._data:
            self._data[key] = TimeSeries[float]()
        return self._data[key]

    def notifier(self, name: str) -> Observable:
        """Who is notified when the fixings of ``name`` change.

        # C++ parity: ``IndexManager::notifier`` (indexmanager.cpp:44-51).
        """
        return self._notifiers.setdefault(self._norm(name), Observable())

    def set_history(self, name: str, history: TimeSeries[float]) -> None:
        self.notifier(name).notify_observers()
        self._data[self._norm(name)] = history

    def clear_history(self, name: str) -> None:
        self.notifier(name).notify_observers()
        self._data.pop(self._norm(name), None)

    def clear_histories(self) -> None:
        for name in list(self._data):
            self.notifier(name).notify_observers()
        self._data.clear()

    def histories(self) -> list[str]:
        return list(self._data.keys())

    def has_historical_fixing(self, name: str, fixing_date: Date) -> bool:
        key = self._norm(name)
        return key in self._data and self._data[key][fixing_date] is not None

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
        history = self.get_history(name)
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
