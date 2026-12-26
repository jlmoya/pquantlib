"""Visitors.

# C++ parity: ql/patterns/visitor.hpp @ v1.44.1 — ``AcyclicVisitor`` and ``Visitor<T>``.

In C++ a visitor inherits from ``Visitor<T>`` for each class that it visits,
and ``accept`` asks for the one of the class it is written for with a
``dynamic_cast``. Here it is asked with :meth:`AcyclicVisitor.visitor_of`, and
what visits one class is a function::

    class Strikes:
        def __init__(self) -> None:
            self.strikes: list[float] = []

        def visitor_of(self, visited: type) -> Visitor[Any] | None:
            return {PlainVanillaPayoff: self.vanilla, Payoff: self.other}.get(visited)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

type Visitor[T] = Callable[[T], None]
"""What visits the objects of one class."""


@runtime_checkable
class AcyclicVisitor(Protocol):
    """An object that visits some classes."""

    def visitor_of(self, visited: type) -> Visitor[Any] | None:
        """The function that visits objects as a ``visited``; ``None`` when this visitor does not know the class."""
        ...


@runtime_checkable
class Visitable(Protocol):
    def accept(self, visitor: AcyclicVisitor) -> None: ...


def visit_as(visited: type, target: object, visitor: object) -> bool:
    """Hand ``target`` to the visitor as a ``visited``. Tells whether the visitor knows that class."""
    visit = visitor.visitor_of(visited) if isinstance(visitor, AcyclicVisitor) else None
    if visit is None:
        return False
    visit(target)
    return True
