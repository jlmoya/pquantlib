"""Time grids.

# C++ parity: test-suite/timegrid.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.time.time_grid import TimeGrid


def test_constructor_additional_steps() -> None:
    grid = TimeGrid.with_mandatory_and_steps([1.0, 2.0, 4.0], 8)
    # 8 even steps from 0 to 4
    assert list(grid) == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]


def test_constructor_mandatory_steps() -> None:
    grid = TimeGrid.with_mandatory([0.0, 1.0, 2.0, 4.0])
    # all times that were given, and no other
    assert list(grid) == [0.0, 1.0, 2.0, 4.0]


def test_constructor_additional_steps_automatically() -> None:
    grid = TimeGrid.with_mandatory_and_steps([0.0, 1.0, 2.0, 4.0], 0)
    # the step is the smallest distance between two of the times
    assert list(grid) == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_constructor_even_steps() -> None:
    assert list(TimeGrid.regular(10.0, 5)) == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]


def test_constructor_empty_iterator() -> None:
    with pytest.raises(LibraryException):
        TimeGrid.with_mandatory([])


def test_constructor_negative_values_in_iterator() -> None:
    with pytest.raises(LibraryException):
        TimeGrid.with_mandatory([-3.0, 1.0, 4.0, 5.0])


def test_index() -> None:
    # the grid gets a further point at 0
    grid = TimeGrid.with_mandatory([1.0, 2.0, 5.0])
    assert grid.size() == 4

    for i, t in enumerate((0.0, 1.0, 2.0, 5.0)):
        assert grid.index(t) == i
    for t in (-2.0, -0.1, 0.5, 1.1, 2.9, 5.1):
        with pytest.raises(LibraryException, match="using inadequate time grid"):
            grid.index(t)


def test_closest_index() -> None:
    assert TimeGrid.with_mandatory([1.0, 2.0, 5.0]).closest_index(4) == 3


def test_closest_time() -> None:
    assert TimeGrid.with_mandatory([1.0, 2.0, 5.0]).closest_time(4) == 5


def test_mandatory_times() -> None:
    times = [1.0, 2.0, 4.0]
    assert list(TimeGrid.with_mandatory_and_steps(times, 8).mandatory_times) == times
