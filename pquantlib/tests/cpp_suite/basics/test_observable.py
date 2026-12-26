"""Observers.

# C++ parity: test-suite/observable.cpp (v1.44.1). The other cases are in tests/patterns/test_observable_cpp.py and
tests/patterns/test_observer.py. C++ compiles the two with a thread only with QL_ENABLE_THREAD_SAFE_OBSERVER_PATTERN;
here they do not need a build of their own.
"""

from __future__ import annotations

import threading
import time
import weakref
from collections import deque
from collections.abc import Iterator

import pytest

from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote


@pytest.fixture(autouse=True)
def _updates_enabled_again() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    yield
    ObservableSettings().enable_updates()


class _UpdateCounter:
    def __init__(self) -> None:
        self.counter = 0

    def update(self) -> None:
        self.counter += 1


class _GarbageCollector:
    """Lets go of the observers that it is given in a thread of its own."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._terminate = threading.Event()
        self._objects: deque[_UpdateCounter] = deque()
        self._thread = threading.Thread(target=self._run)
        self._thread.start()

    def add(self, observer: _UpdateCounter) -> None:
        with self._lock:
            self._objects.append(observer)

    def _run(self) -> None:
        while not self._terminate.is_set():
            with self._lock:
                size = len(self._objects)
            if size > 20:
                while size > 0:
                    with self._lock:
                        self._objects.popleft()
                        size = len(self._objects)
            time.sleep(0.002)
        self._objects.clear()

    def terminate(self) -> None:
        self._terminate.set()
        self._thread.join()


def _alive(references: list[weakref.ref[_UpdateCounter]]) -> int:
    return sum(reference() is not None for reference in references)


def test_async_garbag_collector() -> None:
    """Observers disappear in one thread while another notifies them."""
    quote = SimpleQuote(-1.0)
    references: list[weakref.ref[_UpdateCounter]] = []
    collector = _GarbageCollector()
    try:
        for _ in range(10000):
            observer = _UpdateCounter()
            references.append(weakref.ref(observer))
            quote.register_with(observer)
            collector.add(observer)
            del observer
            for j in range(10):
                quote.set_value(float(j))
    finally:
        collector.terminate()

    assert _alive(references) == 0


def test_multi_threading_global_settings() -> None:
    """Observers disappear in one thread while another defers their notifications."""
    quote = SimpleQuote(-1.0)
    ObservableSettings().disable_updates(deferred=True)
    references: list[weakref.ref[_UpdateCounter]] = []
    kept: list[_UpdateCounter] = []
    collector = _GarbageCollector()
    try:
        for i in range(4000):
            observer = _UpdateCounter()
            references.append(weakref.ref(observer))
            quote.register_with(observer)
            if i % 4 == 0:
                kept.append(observer)
                for j in range(5):
                    quote.set_value(float(j))
            collector.add(observer)
            del observer
    finally:
        collector.terminate()

    assert _alive(references) == len(kept)
    assert {o.counter for o in kept} == {0}, "a notification was not blocked"

    ObservableSettings().enable_updates()
    assert {o.counter for o in kept} == {1}, "not exactly one notification was sent"


def test_empty_observer_list() -> None:
    """An observer that observes nothing can unregister."""
    SimpleQuote(10.0).unregister_with(_UpdateCounter())
