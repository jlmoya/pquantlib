"""Observer / Observable pattern.

# C++ parity: ql/patterns/observable.hpp (v1.44.1).

As in C++, an observable does not keep its observers alive, but an observer keeps alive what it watches: C++'s
``Observable`` holds plain pointers and its ``Observer`` shared ones.
"""

from __future__ import annotations

import gc
import traceback
import weakref
from typing import Protocol, runtime_checkable

from pquantlib.exceptions import LibraryException


@runtime_checkable
class Observer(Protocol):
    """Anything with an ``update()`` method is an Observer."""

    def update(self) -> None: ...


class Updates:
    """Whether notifications are sent, dropped, or kept until they are sent again.

    # C++ parity: ``class ObservableSettings`` (ql/patterns/observable.hpp). Its methods are on the Python class of
    # that name, which also holds the C++ ``Settings``.
    """

    enabled: bool = True
    deferred: bool = False
    waiting: weakref.WeakSet[Observer] = weakref.WeakSet()

    @classmethod
    def disable(cls, deferred: bool) -> None:
        cls.enabled = False
        cls.deferred = deferred

    @classmethod
    def enable(cls) -> None:
        cls.enabled = True
        cls.deferred = False
        try:
            _update_all(cls.waiting)
        finally:
            cls.waiting.clear()


def _update_all(observers: weakref.WeakSet[Observer]) -> None:
    """Update every observer, then report the last failure: the others must not stay in an outdated state.

    An observer that nothing refers to any more does not count. In C++ it is destroyed with its last owner; here it can
    wait for the garbage collector, and may then refuse a new evaluation date, such as a smile that has expired.
    """
    failures: list[tuple[weakref.ref[Observer], Exception]] = []
    for reference in [weakref.ref(o) for o in observers]:
        observer = reference()
        if observer is None or observer not in observers:  # unregistered by an earlier one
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
        self._observers: weakref.WeakSet[Observer] = weakref.WeakSet()

    def register_with(self, observer: Observer) -> None:
        self._observers.add(observer)
        _watched_by(observer)[id(self)] = self

    def unregister_with(self, observer: Observer) -> None:
        self._observers.discard(observer)
        _watched_by(observer).pop(id(self), None)
        Updates.waiting.discard(observer)

    def notify_observers(self) -> None:
        if Updates.enabled:
            _update_all(self._observers)
        elif Updates.deferred:
            Updates.waiting.update(self._observers)


def observe(observer: Observer, subject: object) -> None:
    """Register ``observer`` with ``subject``; ``None``, the port's empty handle, notifies nobody."""
    if isinstance(subject, Observable):
        subject.register_with(observer)


def stop_observing(observer: Observer, subject: object) -> None:
    """Undo :func:`observe`."""
    if isinstance(subject, Observable):
        subject.unregister_with(observer)
