"""What the cases of this area repeat: a list of the checks that fail, and a quote that is linked later."""

from __future__ import annotations

from types import TracebackType
from typing import Self

from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.time.date import Date
from pquantlib.time.month import Month


def date(day: int, month: Month, year: int) -> Date:
    return Date.from_ymd(day, month, year)


def set_evaluation_date(d: Date) -> None:
    ObservableSettings().evaluation_date = d


class Checks:
    """Used in a ``with`` statement, whose end fails if one of the checks did: one run shows all of them."""

    def __init__(self) -> None:
        self._failures: list[str] = []
        self._count = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        if error is None:
            assert self._count > 0, "nothing was checked"
            assert not self._failures, f"{len(self._failures)} failures\n" + "\n".join(self._failures)

    def that(self, condition: bool, *context: object) -> None:
        self._count += 1
        if not condition:
            self._failures.append(" ".join(map(str, context)))

    def equal(self, calculated: object, expected: object, *context: object) -> None:
        self.that(calculated == expected, *context, f"calculated {calculated}, expected {expected}")

    def close(self, calculated: float, expected: float, tolerance: float, *context: object) -> None:
        """The difference is at most ``tolerance``."""
        self.that(
            abs(calculated - expected) <= tolerance,
            *context,
            f"calculated {calculated!r}, expected {expected!r}, tolerance {tolerance}",
        )

    def close_percent(self, calculated: float, expected: float, percent: float, *context: object) -> None:
        """``QL_CHECK_CLOSE``: the difference relative to each of the two numbers, in percent."""
        self.that(
            abs(calculated - expected) <= percent / 100.0 * min(abs(calculated), abs(expected)),
            *context,
            f"calculated {calculated!r}, expected {expected!r}, tolerance {percent}%",
        )


class RelinkableQuote(Quote):
    """``RelinkableHandle<Quote>``."""

    def __init__(self, quote: Quote | None = None) -> None:
        super().__init__()
        self._link: Quote | None = quote
        if quote is not None:
            quote.register_with(self)

    def link_to(self, quote: Quote) -> None:
        if self._link is not None:
            self._link.unregister_with(self)
        self._link = quote
        quote.register_with(self)
        self.notify_observers()

    def update(self) -> None:
        self.notify_observers()

    def value(self) -> float:
        assert self._link is not None, "empty Handle cannot be dereferenced"
        return self._link.value()

    def is_valid(self) -> bool:
        return self._link is not None and self._link.is_valid()
