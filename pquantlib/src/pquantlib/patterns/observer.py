"""Observer / Observable pattern.

# C++ parity: ql/patterns/observable.{hpp,cpp} (v1.44.1).

As the set of pointers in C++, the observers of an observable are a set of
objects: one that registers twice is told once, and two that are equal are
still two. They are told in the order of their registration.

An observable does not keep its observers alive, but an observer keeps alive
what it watches: C++'s ``Observable`` holds plain pointers and its
``Observer`` shared ones.
"""

from __future__ import annotations

import gc
import traceback
import weakref
from collections.abc import Generator
from contextlib import contextmanager
from typing import ClassVar, Protocol, runtime_checkable

from pquantlib.exceptions import LibraryException


@runtime_checkable
class Observer(Protocol):
    """Anything with an ``update()`` method is an Observer."""

    def update(self) -> None: ...


type _Observers = weakref.WeakValueDictionary[int, Observer]
"""The observers by their identity, in the order in which they came."""


class Updates:
    """Whether notifications are sent, dropped, or kept until they are sent again.

    # C++ parity: ``class ObservableSettings`` (ql/patterns/observable.hpp). Its methods are on the Python class of
    # that name, which also holds the C++ ``Settings``.
    """

    enabled: bool = True
    deferred: bool = False
    running: bool = False
    waiting: ClassVar[_Observers] = weakref.WeakValueDictionary()

    @classmethod
    def disable(cls, deferred: bool) -> None:
        cls.enabled = False
        cls.deferred = deferred

    @classmethod
    def enable(cls) -> None:
        cls.enabled = True
        cls.deferred = False
        if cls.waiting:
            cls.running = True
            try:
                _update_all(cls.waiting)
            finally:
                cls.waiting.clear()
                cls.running = False


def _update_all(observers: _Observers) -> None:
    """Update every observer, then report the last failure: the others must not stay in an outdated state.

    An observer that nothing refers to any more does not count. In C++ it is destroyed with its last owner; here it can
    wait for the garbage collector, and may then refuse a new evaluation date, such as a smile that has expired.
    """
    failures: list[tuple[weakref.ref[Observer], Exception]] = []
    for reference in observers.valuerefs():
        observer = reference()
        if observer is None or id(observer) not in observers:  # unregistered by an earlier one
            continue
        try:
            observer.update()
        except Exception as e:
            traceback.clear_frames(e.__traceback__)  # its variables would keep the observer alive
            failures.append((reference, e))
        del observer
    if failures:
        gc.collect()
        errors = [error for reference, error in failures if reference() is not None]
        if errors:
            raise LibraryException(f"could not notify one or more observers: {errors[-1]}") from errors[-1]


def _watched_by(observer: Observer) -> dict[int, Observable]:
    """What the observer keeps alive, by identity: observables may compare equal without being the same.

    An observer with ``__slots__`` and no ``__dict__`` has no room for them: it must refer to what it watches itself.

    # C++ parity: ``Observer::observables_`` (ql/patterns/observable.hpp:158).
    """
    if not hasattr(observer, "__dict__"):
        return {}
    return vars(observer).setdefault("_watched_observables", {})


class Observable:
    """Subject that notifies registered observers on demand."""

    def __init__(self) -> None:
        self._observers: _Observers = weakref.WeakValueDictionary()

    def observers(self) -> list[Observer]:
        return list(self._observers.values())

    def register_with(self, observer: Observer) -> bool:
        """Notify the observer from now on. Returns whether it was not registered before."""
        is_new = id(observer) not in self._observers
        self._observers[id(observer)] = observer
        _watched_by(observer)[id(self)] = self
        return is_new

    def unregister_with(self, observer: Observer) -> int:
        """Notify the observer no more. Returns the number of registrations that this ended: 0 or 1."""
        was_registered = self._observers.pop(id(observer), None) is not None
        _watched_by(observer).pop(id(self), None)
        # v1.44.1 observable.hpp:208-213 cancels only during deferral or delivery.
        if Updates.deferred or Updates.running:
            Updates.waiting.pop(id(observer), None)
        return int(was_registered)

    def notify_observers(self) -> None:
        if Updates.enabled:
            _update_all(self._observers)
        elif Updates.deferred:
            Updates.waiting.update(self._observers)


class KeepsObservables:
    """An observer that can stop observing all that it observes.

    # C++ parity: ``Observer::unregisterWithAll`` (ql/patterns/observable.hpp, v1.44.1), which every observer of C++ has.
    # In the port only those have it that are asked for it, which are the cash flows.
    """

    def unregister_with_all(self) -> None:
        """Observe nothing any more; what was calculated stays until ``update`` is called."""
        assert isinstance(self, Observer)
        for observable in list(_watched_by(self).values()):
            observable.unregister_with(self)


def observe(observer: Observer, subject: object) -> None:
    """Register ``observer`` with ``subject``; ``None``, the port's empty handle, notifies nobody."""
    if isinstance(subject, Observable):
        subject.register_with(observer)


def register_with_observables(observer: Observer, other: object) -> None:
    """Register ``observer`` with everything that ``other`` observes, but not with ``other`` itself.

    # C++ parity: ``Observer::registerWithObservables`` (ql/patterns/observable.hpp:247-252, v1.44.1).
    """
    if isinstance(other, Observer):
        for observable in list(_watched_by(other).values()):
            observable.register_with(observer)


def stop_observing(observer: Observer, subject: object) -> None:
    """Undo :func:`observe`."""
    if isinstance(subject, Observable):
        subject.unregister_with(observer)


@contextmanager
def unobserved(*subjects: object) -> Generator[None]:
    """What begins to observe one of the subjects in this block does not observe it afterwards.

    An instrument on a curve that is still under construction must not hear of every step. Who built it calls its
    ``deep_update`` or ``recalculate`` before asking for a result; until then it keeps the one that it has.

    # C++ parity: ``RelinkableHandle::linkTo(h, registerAsObserver = false)`` (ql/handle.hpp:148-157, v1.44.1).
    """
    observables = [s for s in subjects if isinstance(s, Observable)]
    before = [set(map(id, o.observers())) for o in observables]
    try:
        yield
    finally:
        for observable, known in zip(observables, before, strict=True):
            for observer in observable.observers():
                if id(observer) not in known:
                    observable.unregister_with(observer)
