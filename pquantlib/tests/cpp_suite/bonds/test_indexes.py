"""Indexes: the fixings they share, their dates and their conventions.

# C++ parity: test-suite/indexes.cpp (v1.44.1).
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pytest

from pquantlib.currencies.asia import ILSCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.business_252 import Business252
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.ibor.cdi import Cdi
from pquantlib.indexes.ibor.custom import CustomIborIndex
from pquantlib.indexes.ibor.euribor import Euribor3M, Euribor6M
from pquantlib.indexes.ibor.shir import Shir
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.interest_rate_index import InterestRateIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.bespoke_calendar import BespokeCalendar
from pquantlib.time.calendars.brazil import Brazil
from pquantlib.time.calendars.israel import Israel, IsraelMarket
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date
from tests.cpp_suite.utilities import Flag


@pytest.mark.parametrize(("make_index", "fixing"), [(Euribor6M, -0.003), (BMAIndex, 0.01)])
def test_fixing_observability(make_index: Callable[[], InterestRateIndex], fixing: float) -> None:
    """An index hears of a fixing that is added through another instance of it."""
    observed = make_index()
    flag = Flag()
    observed.register_with(flag)
    flag.lower()

    index = make_index()
    d = ObservableSettings().evaluation_date_or_today()
    while not index.is_valid_fixing_date(d):
        d += 1
    index.add_fixing(d, fixing)
    assert flag.is_up(), "Observer was not notified of added fixing"


def test_fixing_has_historical_fixing() -> None:
    euribor_3m, euribor_6m, euribor_6m_a = Euribor3M(), Euribor6M(), Euribor6M()
    today = ObservableSettings().evaluation_date_or_today()
    while not euribor_6m.is_valid_fixing_date(today):
        today -= 1

    def found() -> list[bool]:
        return [index.has_historical_fixing(today) for index in (euribor_3m, euribor_6m, euribor_6m_a)]

    euribor_6m.add_fixing(today, 0.01)
    assert found() == [False, True, True]

    IndexManager().clear_histories()
    assert found() == [False, False, False]


def test_tenor_normalization() -> None:
    def index(length: int, units: TimeUnit) -> IborIndex:
        return IborIndex(
            "foo",
            Period(length, units),
            2,
            Currency(),
            TARGET(),
            BusinessDayConvention.Following,
            False,
            Actual360(),
        )

    assert index(12, TimeUnit.Months).name() == index(1, TimeUnit.Years).name()

    test_date = date(28, Month.April, 2023)
    maturity_6d = index(6, TimeUnit.Days).maturity_date(test_date)
    maturity_7d = index(7, TimeUnit.Days).maturity_date(test_date)
    assert maturity_6d < maturity_7d


def test_custom_ibor_index() -> None:
    january = Month.January

    def calendar(name: str, holidays: list[Date]) -> BespokeCalendar:
        result = BespokeCalendar(name)
        for holiday in holidays:
            result.add_holiday(holiday)
        return result

    fixing_calendar = calendar("Fixings", [date(8, january, 2025)])
    value_calendar = calendar("Value", [date(21, january, 2025)])
    maturity_calendar = calendar(
        "Maturity",
        [
            date(7, january, 2025),
            date(15, january, 2025),
            date(23, Month.April, 2025),
            date(30, Month.April, 2025),
        ],
    )
    ibor = CustomIborIndex(
        "Custom Ibor",
        Period(3, TimeUnit.Months),
        2,
        Currency(),
        fixing_calendar,
        value_calendar,
        maturity_calendar,
        BusinessDayConvention.ModifiedFollowing,
        True,
        Actual360(),
    )

    with Checks() as checks:
        for name, index in (("index", ibor), ("clone", ibor.clone(None))):
            checks.equal(index.fixing_calendar(), fixing_calendar, name, "fixing calendar")
            checks.equal(index.value_calendar(), value_calendar, name, "value calendar")
            checks.equal(index.maturity_calendar(), maturity_calendar, name, "maturity calendar")

            message = "Fixing date January 8th, 2025 is not valid"
            with pytest.raises(LibraryException, match=re.escape(message)):
                index.value_date(date(8, january, 2025))

            for fixing_day, value_day in ((7, 9), (13, 16), (20, 23)):
                value_date = index.value_date(date(fixing_day, january, 2025))
                checks.equal(value_date, date(value_day, january, 2025), name, "value date for", fixing_day)

            for value_day, fixing_day in ((23, 20), (16, 14), (10, 7)):
                fixing_date = index.fixing_date(date(value_day, january, 2025))
                checks.equal(fixing_date, date(fixing_day, january, 2025), name, "fixing date for", value_day)

            for value_date, maturity_date in (
                (date(23, january, 2025), date(24, Month.April, 2025)),
                (date(30, january, 2025), date(29, Month.April, 2025)),
                (date(28, Month.February, 2025), date(31, Month.May, 2025)),
            ):
                checks.equal(index.maturity_date(value_date), maturity_date, name, "maturity for", value_date)


def test_cdi_index() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    curve = FlatForward(today, SimpleQuote(0.05), Business252())
    calendar = Brazil(Brazil.Market.Settlement)

    fixing_date = calendar.advance(today, 1, TimeUnit.Months)
    forecast = Cdi(curve).forecast_fixing(fixing_date)
    assert abs(0.05127 - forecast) < 1e-5, forecast

    next_date = calendar.advance(fixing_date, 1, TimeUnit.Days)
    approximation = (curve.discount(fixing_date) / curve.discount(next_date)) ** 252.0 - 1.0
    assert abs(approximation - forecast) < 1e-6, (approximation, forecast)


def test_shir_index() -> None:
    shir = Shir()
    assert shir.family_name() == "Shir"
    assert shir.fixing_days() == 0
    assert shir.currency() == ILSCurrency()
    assert shir.fixing_calendar() == Israel(IsraelMarket.SHIR)
    assert shir.day_counter() == Actual365Fixed()
