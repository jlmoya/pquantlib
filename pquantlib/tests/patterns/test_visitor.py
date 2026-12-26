"""Tests for pquantlib.patterns.visitor."""

from __future__ import annotations

from typing import Any

from pquantlib.patterns.visitor import AcyclicVisitor, Visitable, Visitor, visit_as


class _Doubles:
    """Visits numbers, and nothing else."""

    def __init__(self) -> None:
        self.last_visited: float | None = None

    def visitor_of(self, visited: type) -> Visitor[Any] | None:
        return self._double if visited is _Number else None

    def _double(self, target: _Number) -> None:
        self.last_visited = target.value * 2


class _Number:
    def __init__(self, value: float) -> None:
        self.value: float = value

    def accept(self, visitor: AcyclicVisitor) -> None:
        visit_as(_Number, self, visitor)


def test_protocols() -> None:
    assert isinstance(_Doubles(), AcyclicVisitor)
    assert isinstance(_Number(3.0), Visitable)
    assert not isinstance(_Number(3.0), AcyclicVisitor)


def test_visitor_visits_the_class_it_knows() -> None:
    visitor = _Doubles()
    _Number(3.0).accept(visitor)
    assert visitor.last_visited == 6.0
    assert visit_as(_Number, _Number(4.0), visitor)
    assert visitor.last_visited == 8.0


def test_visitor_does_not_visit_other_classes() -> None:
    visitor = _Doubles()
    assert not visit_as(int, 3, visitor)
    assert not visit_as(_Number, _Number(3.0), object())
    assert visitor.last_visited is None
