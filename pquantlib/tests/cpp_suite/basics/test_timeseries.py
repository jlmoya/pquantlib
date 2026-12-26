"""Historical data by date.

# C++ parity: test-suite/timeseries.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.prices import IntervalPrice
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.time_series import TimeSeries
from pquantlib.time.time_unit import TimeUnit

from ._tools import APR, MAR, date

_DATES = [date(25, MAR, 2005), date(29, MAR, 2005), date(15, MAR, 2005)]
_PRICES = [25.0, 23.0, 20.0]


def test_construction() -> None:
    ts = TimeSeries[float]()
    ts[date(25, MAR, 2005)] = 1.2
    ts[date(29, MAR, 2005)] = 2.3
    ts[date(15, MAR, 2005)] = 0.3

    assert ts.items()[0] == (date(15, MAR, 2005), 0.3)

    ts[date(15, MAR, 2005)] = 4.0
    assert ts.items()[0] == (date(15, MAR, 2005), 4.0)

    ts[date(15, MAR, 2005)] = 3.5
    assert ts.items()[0] == (date(15, MAR, 2005), 3.5)


def test_interval_price() -> None:
    dates = [date(25, MAR, 2005), date(29, MAR, 2005)]
    open_ = [1.3, 2.3]
    close = [2.3, 3.4]
    high = [3.4, 3.5]
    low = [3.4, 3.2]
    series = IntervalPrice.make_series(dates, open_, close, high, low)
    assert series.dates() == tuple(dates)


def test_iterating_default_container() -> None:
    ts = TimeSeries[float].from_pairs(_DATES, _PRICES)
    assert list(ts) == [_DATES[2], _DATES[0], _DATES[1]]
    assert [value for _, value in ts.items()] == [_PRICES[2], _PRICES[0], _PRICES[1]]


def test_custom_container() -> None:
    """C++ takes a hash map in place of its sorted one. The series here always has a hash map."""
    ts = TimeSeries[int]()
    d0, d1 = date(25, MAR, 2005), date(25, APR, 2005)
    calendar = UnitedStates(UnitedStates.Market.NYSE)
    i, d = 0, d0
    while d < d1:
        ts[d] = i
        i, d = i + 1, calendar.advance(d, 1, TimeUnit.Days)

    i, d = 0, d0
    while d < d1:
        assert ts[d] == i
        i, d = i + 1, calendar.advance(d, 1, TimeUnit.Days)


def test_inspectors() -> None:
    ts = TimeSeries[float].from_pairs(_DATES, _PRICES)
    assert ts.first_date() == date(15, MAR, 2005)
    assert ts.last_date() == date(29, MAR, 2005)
    assert ts.size() == 3
    assert not ts.empty()


def test_utilities() -> None:
    ts = TimeSeries[float].from_pairs(_DATES, _PRICES)
    assert ts.find(date(15, MAR, 2005)) == (date(15, MAR, 2005), 20)
    assert ts.size() == 3
    assert ts.find(date(25, MAR, 2005)) == (date(25, MAR, 2005), 25)
    assert ts.size() == 3
    assert ts.find(date(29, MAR, 2005)) == (date(29, MAR, 2005), 23)
    assert ts.size() == 3
    # a date without a value is entered
    assert ts.find(date(1, MAR, 2005))[0] == date(1, MAR, 2005)
    assert ts.size() == 4

    ts = TimeSeries[float].from_pairs(_DATES, _PRICES)
    assert ts.dates() == (_DATES[2], _DATES[0], _DATES[1])
    assert ts.values() == (_PRICES[2], _PRICES[0], _PRICES[1])
