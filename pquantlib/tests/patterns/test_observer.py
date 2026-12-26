"""Tests for pquantlib.patterns.observer (Observable + Observer Protocol)."""

from __future__ import annotations

import gc
import traceback
import weakref
from collections.abc import Iterator

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable, Observer, unobserved
from pquantlib.quotes.derived_quote import DerivedQuote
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
    # an observer is registered once, so count is 1 not 2.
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
    """# C++ parity: test-suite/observable.cpp, testObservableSettings."""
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


class _Refuses:
    def __init__(self) -> None:
        self.cycle = self  # only the garbage collector frees this object

    def update(self) -> None:
        raise LibraryException("refused")


def test_an_observer_nobody_uses_any_more_cannot_refuse() -> None:
    """In C++ it is destroyed with its last owner, here it can wait for the garbage collector."""
    subject = Observable()
    subject.register_with(_Refuses())
    subject.notify_observers()


def test_an_observer_in_use_can_refuse() -> None:
    subject = Observable()
    in_use = _Refuses()
    subject.register_with(in_use)
    with pytest.raises(LibraryException, match="could not notify one or more observers: refused") as failure:
        subject.notify_observers()
    cause = failure.value.__cause__
    assert cause is not None
    assert [frame.name for frame in traceback.extract_tb(cause.__traceback__)][-1] == "update"


@pytest.mark.usefixtures("_updates_enabled_again")
@pytest.mark.parametrize("deferred", [False, True])
def test_an_observer_unregistered_by_an_earlier_one_is_not_updated(deferred: bool) -> None:
    """C++ goes through the set of observers itself, not through a copy."""
    settings = ObservableSettings()
    subject = Observable()

    class _RemovesTheOthers(_Counter):
        def update(self) -> None:
            super().update()
            for other in observers:
                if other is not self:
                    subject.unregister_with(other)

    observers = [_RemovesTheOthers() for _ in range(5)]
    for observer in observers:
        subject.register_with(observer)
    if deferred:
        settings.disable_updates(deferred=True)
    subject.notify_observers()
    settings.enable_updates()
    assert sum(observer.count for observer in observers) == 1


def test_an_observer_keeps_alive_what_it_watches() -> None:
    """C++ parity: ql/patterns/observable.hpp:121 (v1.44.1), ``Observer`` holds shared pointers to its observables.

    So the middle of a chain stays, although only its observer knows it: quote -> derived quote -> observer.
    """
    quote = SimpleQuote(1.0)
    counter = _Counter()
    middle = DerivedQuote(quote, lambda x: 2.0 * x)
    middle.register_with(counter)
    del middle
    gc.collect()
    quote.set_value(2.0)
    assert counter.count == 1


def test_an_observer_lets_go_of_what_it_no_longer_watches() -> None:
    """C++ parity: ql/patterns/observable.hpp (v1.44.1), ``Observer::unregisterWith`` drops its shared pointer."""
    quote = SimpleQuote(1.0)
    counter = _Counter()
    quote.register_with(counter)
    alive = weakref.ref(quote)
    quote.unregister_with(counter)
    del quote
    gc.collect()
    assert alive() is None


def test_an_observer_and_what_it_watches_are_freed_together() -> None:
    quote = SimpleQuote(1.0)
    counter = _Counter()
    quote.register_with(counter)
    alive = weakref.ref(quote), weakref.ref(counter)
    del quote, counter
    gc.collect()
    assert [a() for a in alive] == [None, None]


def test_an_observer_without_room_for_attributes_is_notified_and_removed() -> None:
    class Slotted:
        __slots__ = ("__weakref__", "count")

        def __init__(self) -> None:
            self.count = 0

        def update(self) -> None:
            self.count += 1

    quote = SimpleQuote(1.0)
    observer = Slotted()
    quote.register_with(observer)
    quote.set_value(2.0)
    quote.unregister_with(observer)
    quote.set_value(3.0)
    assert observer.count == 1


def test_what_starts_to_observe_in_an_unobserved_block_does_not_go_on() -> None:
    subject, other = Observable(), Observable()
    old, new = _Counter(), _Counter()
    subject.register_with(old)

    @unobserved(subject, None)  # None is a curve that is not there
    def register_and_fail() -> None:
        for observable in (subject, other):
            observable.register_with(old)
            observable.register_with(new)
        subject.notify_observers()
        assert (old.count, new.count) == (1, 1)
        raise LibraryException("the block ends early")

    with pytest.raises(LibraryException, match="the block ends early"):
        register_and_fail()
    subject.notify_observers()
    assert (old.count, new.count) == (2, 1)
    other.notify_observers()
    assert (old.count, new.count) == (3, 2)
