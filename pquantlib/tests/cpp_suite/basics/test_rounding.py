"""Decimal rounding.

# C++ parity: test-suite/rounding.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.math.closeness import close
from pquantlib.math.rounding import (
    CeilingTruncation,
    ClosestRounding,
    DownRounding,
    FloorTruncation,
    Rounding,
    UpRounding,
)

# number, digits, and the number rounded to the closest, up, down, as Floor and as Ceiling
_ROWS = [
    (0.86313513, 5, 0.86314, 0.86314, 0.86313, 0.86314, 0.86313),
    (0.86313, 5, 0.86313, 0.86313, 0.86313, 0.86313, 0.86313),
    (-7.64555346, 1, -7.6, -7.7, -7.6, -7.6, -7.6),
    (0.13961605, 2, 0.14, 0.14, 0.13, 0.14, 0.13),
    (0.14344179, 4, 0.1434, 0.1435, 0.1434, 0.1434, 0.1434),
    (-4.74315016, 2, -4.74, -4.75, -4.74, -4.74, -4.74),
    (-7.82772074, 5, -7.82772, -7.82773, -7.82772, -7.82772, -7.82772),
    (2.74137947, 3, 2.741, 2.742, 2.741, 2.741, 2.741),
    (2.13056714, 1, 2.1, 2.2, 2.1, 2.1, 2.1),
    (-1.06228670, 1, -1.1, -1.1, -1.0, -1.0, -1.1),
    (8.29234094, 4, 8.2923, 8.2924, 8.2923, 8.2923, 8.2923),
    (7.90185598, 2, 7.90, 7.91, 7.90, 7.90, 7.90),
    (-0.26738058, 1, -0.3, -0.3, -0.2, -0.2, -0.3),
    (1.78128713, 1, 1.8, 1.8, 1.7, 1.8, 1.7),
    (4.23537260, 1, 4.2, 4.3, 4.2, 4.2, 4.2),
    (3.64369953, 4, 3.6437, 3.6437, 3.6436, 3.6437, 3.6436),
    (6.34542470, 2, 6.35, 6.35, 6.34, 6.35, 6.34),
    (-0.84754962, 4, -0.8475, -0.8476, -0.8475, -0.8475, -0.8475),
    (4.60998652, 1, 4.6, 4.7, 4.6, 4.6, 4.6),
    (6.28794223, 3, 6.288, 6.288, 6.287, 6.288, 6.287),
    (7.89428221, 2, 7.89, 7.90, 7.89, 7.89, 7.89),
]


def _check(rounding_type: type[Rounding], column: int) -> None:
    wrong: list[str] = []
    for row in _ROWS:
        x, precision = row[0], int(row[1])
        calculated = rounding_type(precision)(x)
        if not close(calculated, row[column], 1):
            wrong.append(f"{x} to {precision} digits: {calculated}, expected {row[column]}")
    assert not wrong, "\n".join(wrong)


def test_closest() -> None:
    _check(ClosestRounding, 2)


def test_up() -> None:
    _check(UpRounding, 3)


def test_down() -> None:
    _check(DownRounding, 4)


def test_floor() -> None:
    _check(FloorTruncation, 5)


def test_ceiling() -> None:
    _check(CeilingTruncation, 6)
