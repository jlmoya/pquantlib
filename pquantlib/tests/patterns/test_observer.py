"""Tests for pquantlib.patterns.observer (Observable + Observer Protocol)."""

from __future__ import annotations

import gc
from collections.abc import Iterator

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable, Observer
from pquantlib.quotes.simple_quote import SimpleQuote


class _Counter:
    """Simple Observer that tracks how many times update() was called."""

    def __init__(self) -> None:
        self.count: int = 0

    def update(self) -> None:
        self.count += 1


def test_observer_protocol_is_satisfied_by_a_class_with_update_method() -> None:
    obs = _Counter()
    assert isinstance(obs, Observer)


def test_observable_notifies_all_registered_observers() -> None:
    subject = Observable()
    a, b, c = _Counter(), _Counter(), _Counter()
    subject.register_with(a)
    subject.register_with(b)
    subject.register_with(c)

    subject.notify_observers()

    assert a.count == 1
    assert b.count == 1
    assert c.count == 1


def test_observable_unregister_stops_notifications() -> None:
    subject = Observable()
    a = _Counter()
    subject.register_with(a)
    subject.unregister_with(a)

    subject.notify_observers()

    assert a.count == 0


def test_observable_unregister_idempotent() -> None:
    subject = Observable()
    a = _Counter()
    # Unregistering a never-registered observer is a no-op (no exception).
    subject.unregister_with(a)


def test_observable_weakref_drops_dead_observers() -> None:
    """Observers held only by Observable get GC'd, mirroring C++ weak signals."""
    subject = Observable()
    a = _Counter()
    subject.register_with(a)

    del a
    gc.collect()

    # No live observers; notify should be a no-op.
    subject.notify_observers()


def test_observable_double_register_is_idempotent() -> None:
    subject = Observable()
    a = _Counter()
    subject.register_with(a)
    subject.register_with(a)  # duplicate
    subject.notify_observers()
    # WeakSet ensures a is registered once, so count is 1 not 2.
    assert a.count == 1


class _Failing:
    def update(self) -> None:
        raise ValueError("no quote")


def test_a_failing_observer_does_not_keep_the_others_from_being_notified() -> None:
    subject = Observable()
    counters = [_Counter() for _ in range(5)]
    failing = [_Failing() for _ in range(5)]
    for counter, bad in zip(counters, failing, strict=True):
        subject.register_with(bad)
        subject.register_with(counter)

    with pytest.raises(LibraryException, match="could not notify one or more observers: no quote"):
        subject.notify_observers()

    assert [c.count for c in counters] == [1] * 5


@pytest.fixture
def _updates_enabled_again() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    yield
    ObservableSettings().enable_updates()


@pytest.mark.usefixtures("_updates_enabled_again")
def test_observable_settings() -> None:
    """testObservableSettings of test-suite/observable.cpp."""
    settings = ObservableSettings()
    quote = SimpleQuote(100.0)
    first = _Counter()
    quote.register_with(first)
    assert first.count == 0
    quote.set_value(1.0)
    assert first.count == 1

    settings.disable_updates()
    assert not settings.updates_enabled
    assert not settings.updates_deferred
    quote.set_value(2.0)
    assert first.count == 1
    settings.enable_updates()
    assert first.count == 1

    settings.disable_updates(deferred=True)
    assert not settings.updates_enabled
    assert settings.updates_deferred
    quote.set_value(3.0)
    assert first.count == 1
    settings.enable_updates()
    assert settings.updates_enabled
    assert not settings.updates_deferred
    assert first.count == 2

    second = _Counter()
    quote.register_with(second)
    settings.disable_updates(deferred=True)
    for i in range(10):
        quote.set_value(float(i))
    assert first.count == 2
    settings.enable_updates()
    assert first.count == 3
    assert second.count == 1


@pytest.mark.usefixtures("_updates_enabled_again")
def test_an_observer_that_unregisters_gets_no_deferred_update() -> None:
    settings = ObservableSettings()
    subject = Observable()
    before, during = _Counter(), _Counter()

    class _Unregisters(_Counter):
        def update(self) -> None:
            super().update()
            subject.unregister_with(during)

    remover = _Unregisters()
    subject.register_with(before)
    subject.register_with(during)
    subject.register_with(remover)
    settings.disable_updates(deferred=True)
    subject.notify_observers()
    subject.unregister_with(before)
    settings.enable_updates()
    assert before.count == 0
    assert remover.count == 1
    assert during.count <= 1  # C++ gives no order either


@pytest.mark.usefixtures("_updates_enabled_again")
def test_deferred_updates_reach_everyone_when_one_fails() -> None:
    settings = ObservableSettings()
    subject = Observable()
    counters = [_Counter() for _ in range(5)]
    failing = _Failing()
    subject.register_with(failing)
    for counter in counters:
        subject.register_with(counter)
    settings.disable_updates(deferred=True)
    subject.notify_observers()
    with pytest.raises(LibraryException, match="could not notify one or more observers: no quote"):
        settings.enable_updates()
    assert [c.count for c in counters] == [1] * 5
    settings.disable_updates(deferred=True)
    settings.enable_updates()  # nothing is left from before
    assert [c.count for c in counters] == [1] * 5
