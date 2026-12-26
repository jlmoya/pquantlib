"""Prices.

# C++ parity: test-suite/prices.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.prices import IntervalPrice, IntervalPriceType, mid_equivalent, mid_safe
from pquantlib.time.time_series import TimeSeries

from ._tools import FEB, JAN, MAR, boost_close, date


def test_mid_equivalent() -> None:
    for last, close in ((3, 4), (0, 4), (3, 0), (0, 0)):
        assert boost_close(1.5, mid_equivalent(1, 2, last, close), 1e-14)
        assert mid_equivalent(1, 0, last, close) == 1
        assert mid_equivalent(0, 2, last, close) == 2

    assert mid_equivalent(0, 0, 3, 4) == 3
    assert mid_equivalent(0, 0, 0, 4) == 4
    assert mid_equivalent(0, 0, 3, 0) == 3

    with pytest.raises(LibraryException):
        mid_equivalent(0, 0, 0, 0)


def test_mid_safe() -> None:
    assert boost_close(1.5, mid_safe(1, 2), 1e-14)
    for bid, ask in ((0, 0), (1, 0), (0, 2)):
        with pytest.raises(LibraryException):
            mid_safe(bid, ask)


def test_interval_price_inspectors() -> None:
    p = IntervalPrice(1, 2, 3, 4)
    assert p.open() == 1
    assert p.value(IntervalPriceType.Open) == 1
    assert p.close() == 2
    assert p.value(IntervalPriceType.Close) == 2
    assert p.high() == 3
    assert p.value(IntervalPriceType.High) == 3
    assert p.low() == 4
    assert p.value(IntervalPriceType.Low) == 4


def _values(p: IntervalPrice | None) -> list[float | None]:
    assert p is not None
    return [p.value(t) for t in IntervalPriceType]


def test_interval_price_modifiers() -> None:
    p = IntervalPrice(1, 2, 3, 4)
    p.set_value(11, IntervalPriceType.Open)
    assert _values(p) == [11, 2, 3, 4]
    p.set_value(12, IntervalPriceType.Close)
    assert _values(p) == [11, 12, 3, 4]
    p.set_value(13, IntervalPriceType.High)
    assert _values(p) == [11, 12, 13, 4]
    p.set_value(14, IntervalPriceType.Low)
    assert _values(p) == [11, 12, 13, 14]
    p.set_values(21, 22, 23, 24)
    assert _values(p) == [21, 22, 23, 24]


def _series() -> TimeSeries[IntervalPrice]:
    return IntervalPrice.make_series(
        [date(1, JAN, 2001), date(3, MAR, 2003), date(2, FEB, 2002)],
        open_=[11, 13, 12],
        close=[21, 23, 22],
        high=[31, 33, 32],
        low=[41, 43, 42],
    )


def test_interval_price_make_series() -> None:
    series = _series()
    assert len(series) == 3
    assert _values(series[date(1, JAN, 2001)]) == [11, 21, 31, 41]
    assert _values(series[date(2, FEB, 2002)]) == [12, 22, 32, 42]
    assert _values(series[date(3, MAR, 2003)]) == [13, 23, 33, 43]


def test_interval_price_extract_component() -> None:
    expected_dates = (date(1, JAN, 2001), date(2, FEB, 2002), date(3, MAR, 2003))
    for t, expected in (
        (IntervalPriceType.Open, (11, 12, 13)),
        (IntervalPriceType.Close, (21, 22, 23)),
        (IntervalPriceType.High, (31, 32, 33)),
        (IntervalPriceType.Low, (41, 42, 43)),
    ):
        series = IntervalPrice.extract_component(_series(), t)
        assert len(series) == 3
        assert series.items() == tuple(zip(expected_dates, expected, strict=True)), t.name
