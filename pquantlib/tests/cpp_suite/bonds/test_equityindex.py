"""Fixings of an equity index: past ones, today's, and forecasts from the spot and the curves.

# C++ parity: test-suite/equityindex.cpp (v1.44.1).
"""

from __future__ import annotations

import re

import pytest

from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.month import Month
from tests.cpp_suite.bonds._tools import RelinkableQuote, date, set_evaluation_date
from tests.cpp_suite.utilities import Flag, flat_rate

_TOLERANCE = 1.0e-8
_FORECASTED_DATE = date(20, Month.May, 2030)


class _CommonVars:
    def __init__(self, add_todays_fixing: bool = True) -> None:
        self.calendar = TARGET()
        self.interest = RelinkableYieldTermStructure()
        self.dividend = RelinkableYieldTermStructure()
        self.spot_handle = RelinkableQuote()
        self.index = EquityIndex(
            "eqIndex", self.calendar, EURCurrency(), self.interest, self.dividend, self.spot_handle
        )
        self.today = self.calendar.adjust(date(27, Month.January, 2023))
        if add_todays_fixing:
            self.index.add_fixing(self.today, 8690.0)
        set_evaluation_date(self.today)

        self.interest.link_to(flat_rate(0.03, Actual365Fixed()))
        self.dividend.link_to(flat_rate(0.01, Actual365Fixed()))
        self.spot = SimpleQuote(8700.0)
        self.spot_handle.link_to(self.spot)


def test_todays_fixing() -> None:
    v = _CommonVars()
    assert abs(v.index.fixing(v.today) - 8690.0) <= _TOLERANCE
    # the forecast of today's fixing is the spot
    assert abs(v.index.fixing(v.today, True) - 8700.0) <= _TOLERANCE


def test_todays_fixing_with_spot_as_proxy() -> None:
    v = _CommonVars(add_todays_fixing=False)
    assert abs(v.index.fixing(v.today) - 8700.0) <= _TOLERANCE


def test_fixing_forecast() -> None:
    v = _CommonVars()
    forecast = v.index.fixing(_FORECASTED_DATE)
    expected = (
        v.spot_handle.value() * v.dividend.discount(_FORECASTED_DATE) / v.interest.discount(_FORECASTED_DATE)
    )
    assert abs(forecast - expected) <= _TOLERANCE, (forecast, expected)


def test_fixing_forecast_without_dividend() -> None:
    v = _CommonVars()
    forecast = v.index.clone(v.interest, None, v.spot_handle).fixing(_FORECASTED_DATE)
    expected = v.spot_handle.value() / v.interest.discount(_FORECASTED_DATE)
    assert abs(forecast - expected) <= _TOLERANCE, (forecast, expected)


def test_fixing_forecast_without_spot() -> None:
    """The last past fixing takes the place of the spot."""
    v = _CommonVars()
    index = v.index.clone(v.interest, v.dividend, None)
    forecast = index.fixing(_FORECASTED_DATE)
    past_fixing = index.past_fixing(v.today)
    assert past_fixing is not None
    expected = past_fixing * v.dividend.discount(_FORECASTED_DATE) / v.interest.discount(_FORECASTED_DATE)
    assert abs(forecast - expected) <= _TOLERANCE, (forecast, expected)


def test_fixing_forecast_without_spot_and_historical_fixing() -> None:
    v = _CommonVars(add_todays_fixing=False)
    index = v.index.clone(v.interest, v.dividend, None)
    message = "Cannot forecast equity index, missing both spot and historical index"
    with pytest.raises(LibraryException, match=re.escape(message)):
        index.fixing(_FORECASTED_DATE)


def test_spot_change() -> None:
    v = _CommonVars()
    index_spot = v.index.spot()
    assert index_spot is not None

    v.spot_handle.link_to(SimpleQuote(9000.0))
    assert abs(index_spot.value() - 9000.0) <= _TOLERANCE

    v.spot_handle.link_to(v.spot)
    assert abs(index_spot.value() - 8700.0) <= _TOLERANCE


def test_error_when_invalid_fixing_date() -> None:
    v = _CommonVars()
    with pytest.raises(LibraryException, match=re.escape("Fixing date January 1st, 2023 is not valid")):
        v.index.fixing(date(1, Month.January, 2023))


def test_error_when_fixing_missing() -> None:
    v = _CommonVars()
    with pytest.raises(LibraryException, match=re.escape("Missing eqIndex fixing for January 2nd, 2023")):
        v.index.fixing(date(2, Month.January, 2023))


def test_error_when_interest_handle_missing() -> None:
    index = _CommonVars().index.clone(None, None, None)
    message = "null interest rate term structure set to this instance of eqIndex"
    with pytest.raises(LibraryException, match=re.escape(message)):
        index.fixing(_FORECASTED_DATE)


def test_fixing_observability() -> None:
    v = _CommonVars()
    observed = EquityIndex("observableEquityIndex", v.calendar, EURCurrency())
    flag = Flag()
    observed.register_with(flag)
    flag.lower()

    EquityIndex("observableEquityIndex", v.calendar, EURCurrency()).add_fixing(v.today, 100.0)
    assert flag.is_up(), "Observer was not notified of added equity index fixing"


def test_no_error_if_today_is_not_business_day() -> None:
    v = _CommonVars()
    # a Saturday
    set_evaluation_date(date(28, Month.January, 2023))
    without_spot = v.index.clone(v.interest, v.dividend, None)
    v.index.fixing(_FORECASTED_DATE)
    without_spot.fixing(_FORECASTED_DATE)
