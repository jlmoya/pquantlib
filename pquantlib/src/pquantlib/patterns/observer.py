"""Observer / Observable pattern.

# C++ parity: ql/patterns/observable.hpp (v1.42.1) — boost::signals2-backed.

Python uses ``weakref.WeakSet`` for observer storage so that an
Observable does not keep its observers alive (mirrors the C++
weak-binding that prevents cycles in long-lived term-structure graphs).
"""

from __future__ import annotations

import weakref
from collections.abc import Iterable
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
            # an observer can unregister another one that is still waiting
            _update_all(o for o in list(cls.waiting) if o in cls.waiting)
        finally:
            cls.waiting.clear()


def _update_all(observers: Iterable[Observer]) -> None:
    """Update every observer, then report the last failure: the others must not stay in an outdated state."""
    error: Exception | None = None
    for observer in observers:
        try:
            observer.update()
        except Exception as e:
            error = e
    if error is not None:
        raise LibraryException(f"could not notify one or more observers: {error}") from error


class Observable:
    """Subject that notifies registered observers on demand."""

    def __init__(self) -> None:
        self._observers: weakref.WeakSet[Observer] = weakref.WeakSet()

    def register_with(self, observer: Observer) -> None:
        self._observers.add(observer)

    def unregister_with(self, observer: Observer) -> None:
        self._observers.discard(observer)
        Updates.waiting.discard(observer)

    def notify_observers(self) -> None:
        if Updates.enabled:
            _update_all(list(self._observers))  # a copy, because update() may change the registrations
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
