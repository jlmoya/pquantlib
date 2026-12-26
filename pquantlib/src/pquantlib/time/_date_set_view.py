"""Read-only access to a shared set of dates."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Set

from pquantlib.time.date import Date


class DateSetView(Set[Date]):
    """Live membership, with frozen copies for set operations and explicit snapshots."""

    __slots__ = ("_dates",)

    def __init__(self, dates: set[Date]) -> None:
        self._dates = dates

    def __contains__(self, value: object) -> bool:
        return value in self._dates

    def __iter__(self) -> Iterator[Date]:
        return iter(self._dates)

    def __len__(self) -> int:
        return len(self._dates)

    @classmethod
    def _from_iterable[T](cls, it: Iterable[T], /) -> frozenset[T]:
        return frozenset(it)

    def copy(self) -> frozenset[Date]:
        return frozenset(self._dates)

    def issubset(self, other: Iterable[object], /) -> bool:
        return self._dates.issubset(other)

    def issuperset(self, other: Iterable[object], /) -> bool:
        return self._dates.issuperset(other)

    def union[T](self, *others: Iterable[T]) -> frozenset[Date | T]:
        return self.copy().union(*others)

    def intersection(self, *others: Iterable[object]) -> frozenset[Date]:
        return self.copy().intersection(*others)

    def difference(self, *others: Iterable[object]) -> frozenset[Date]:
        return self.copy().difference(*others)

    def symmetric_difference[T](self, other: Iterable[T], /) -> frozenset[Date | T]:
        return self.copy().symmetric_difference(other)
