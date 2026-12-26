"""Futures on SOFR: a curve through their prices, and the pillars of their helpers.

# C++ parity: test-suite/sofrfutures.cpp (v1.44.1).

``testCompoundedRateWithHolidayMaturity`` is in tests/instruments/test_overnight_index_future.py;
``testOvernightIndexFutureRateHelperNotification`` and ``testHelperFuture`` are in
tests/termstructures/yield_/test_overnight_index_future_rate_helper.py.
"""

from __future__ import annotations

import re

import pytest

from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.overnight_index_future import OvernightIndexFuture
from pquantlib.math.interpolations.linear import Linear
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.yield_.overnight_index_future_rate_helper import (
    OvernightIndexFutureRateHelper,
    SofrFutureRateHelper,
)
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from tests.cpp_suite.bonds._tools import Checks, date, set_evaluation_date

_MONTHLY, _QUARTERLY = Frequency.Monthly, Frequency.Quarterly


def _curve(today: Date, quotes: tuple[tuple[Frequency, Month, int, float], ...]) -> PiecewiseYieldCurve:
    helpers = [SofrFutureRateHelper(price, month, year, freq) for freq, month, year, price in quotes]
    return PiecewiseYieldCurve(Discount, today, helpers, Actual365Fixed(), interpolator=Linear())


def test_bootstrap() -> None:
    today = date(26, Month.October, 2018)
    set_evaluation_date(today)

    index = Sofr()
    for day, rate in (
        (1, 0.0222),
        (2, 0.022),
        (3, 0.022),
        (4, 0.0218),
        (5, 0.0216),
        (9, 0.0215),
        (10, 0.0215),
        (11, 0.0217),
        (12, 0.0218),
        (15, 0.0221),
        (16, 0.0218),
        (17, 0.0218),
        (18, 0.0219),
        (19, 0.0219),
        (22, 0.0218),
        (23, 0.0217),
        (24, 0.0218),
        (25, 0.0219),
    ):
        index.add_fixing(date(day, Month.October, 2018), rate)

    curve = _curve(
        today,
        (
            (_MONTHLY, Month.October, 2018, 97.8175),
            (_MONTHLY, Month.November, 2018, 97.770),
            (_MONTHLY, Month.December, 2018, 97.685),
            (_MONTHLY, Month.January, 2019, 97.595),
            (_MONTHLY, Month.February, 2019, 97.590),
            (_MONTHLY, Month.March, 2019, 97.525),
            (_QUARTERLY, Month.March, 2019, 97.440),
            (_QUARTERLY, Month.June, 2019, 97.295),
            (_QUARTERLY, Month.September, 2019, 97.220),
            (_QUARTERLY, Month.December, 2019, 97.170),
            (_QUARTERLY, Month.March, 2020, 97.160),
            (_QUARTERLY, Month.June, 2020, 97.165),
            (_QUARTERLY, Month.September, 2020, 97.175),
        ),
    )

    # test curve with one of the futures
    convexity = SimpleQuote()
    future = OvernightIndexFuture(
        Sofr(curve), date(20, Month.March, 2019), date(19, Month.June, 2019), convexity
    )
    with Checks() as checks:
        for adjustment in (0.0, 0.1):
            convexity.set_value(adjustment)
            expected = 100.0 * (1 - (0.0256 + adjustment))
            checks.close(future.npv(), expected, 1.0e-9, f"future with an adjustment of {adjustment}")


def test_bootstrap_with_juneteenth() -> None:
    """The third Wednesday of June 2024 is Juneteenth, a holiday."""
    today = date(27, Month.June, 2024)
    set_evaluation_date(today)

    index = Sofr()
    for day in (18, 20, 21, 24, 25, 26, 27):
        index.add_fixing(date(day, Month.June, 2024), 0.02)

    curve = _curve(
        today,
        (
            (_QUARTERLY, Month.June, 2024, 97.220),
            (_QUARTERLY, Month.September, 2024, 97.170),
            (_QUARTERLY, Month.December, 2024, 97.160),
            (_QUARTERLY, Month.March, 2025, 97.165),
            (_QUARTERLY, Month.June, 2025, 97.175),
        ),
    )
    future = OvernightIndexFuture(Sofr(curve), date(19, Month.June, 2024), date(18, Month.September, 2024))
    assert abs(future.npv() - 97.220) <= 1.0e-9, future.npv()


def test_pillar_dates() -> None:
    set_evaluation_date(date(15, Month.March, 2024))
    price, index = SimpleQuote(99.0), Sofr()
    value_date, maturity_date = date(20, Month.March, 2024), date(20, Month.June, 2024)

    def helper(pillar: PillarChoice, custom: Date | None = None) -> OvernightIndexFutureRateHelper:
        return OvernightIndexFutureRateHelper(
            price, value_date, maturity_date, index, None, RateAveraging.Compound, pillar, custom
        )

    # the default is LastRelevantDate
    default = OvernightIndexFutureRateHelper(price, value_date, maturity_date, index)
    assert default.pillar_date() == maturity_date

    assert helper(PillarChoice.MaturityDate).pillar_date() == maturity_date

    custom = date(20, Month.April, 2024)
    assert helper(PillarChoice.CustomDate, custom).pillar_date() == custom

    with pytest.raises(LibraryException, match=re.escape("after end of reference period")):
        helper(PillarChoice.CustomDate, date(20, Month.July, 2024))

    custom = date(15, Month.July, 2024)
    sofr_helper = SofrFutureRateHelper(
        price, Month.June, 2024, _QUARTERLY, None, PillarChoice.CustomDate, custom
    )
    assert sofr_helper.pillar_date() == custom
