"""Volatilities from a time series.

# C++ parity: test-suite/volatilitymodels.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.models.volatility.constant_estimator import ConstantEstimator
from pquantlib.models.volatility.simple_local_estimator import SimpleLocalEstimator
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_series import TimeSeries


def test_construction() -> None:
    """C++ checks only that the two estimators can follow each other."""
    series: TimeSeries[float] = TimeSeries()
    series[Date.from_ymd(25, Month.March, 2005)] = 1.2
    series[Date.from_ymd(29, Month.March, 2005)] = 2.3
    series[Date.from_ymd(15, Month.March, 2005)] = 0.3

    local = SimpleLocalEstimator(1 / 360.0).calculate(series)
    assert local.dates() == (Date.from_ymd(25, Month.March, 2005), Date.from_ymd(29, Month.March, 2005))
    assert ConstantEstimator(1).calculate(local).size() == 1
