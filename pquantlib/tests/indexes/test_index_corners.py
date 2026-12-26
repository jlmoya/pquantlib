"""Spreads of swap rates that do not fit, rebates, and fixings on curves with extreme rates, against C++."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise
from pquantlib.indexes.ibor.cdi import Cdi
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap.gbp_libor_swap_isda_fix import GbpLiborSwapIsdaFix
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.rebated_exercise import RebatedExercise
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/indexes/index/corners")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DATES = [Date.from_ymd(16, Month.March, 2016), Date.from_ymd(16, Month.September, 2016)]


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    IndexManager().clear_histories()
    yield
    IndexManager().clear_histories()
    settings.evaluation_date = saved


def _swap(
    days: int = 2,
    currency: Currency | None = None,
    calendar: Calendar | None = None,
    fixed_tenor: Period | None = None,
    convention: BusinessDayConvention = BusinessDayConvention.ModifiedFollowing,
    day_counter: DayCounter | None = None,
) -> SwapIndex:
    return SwapIndex(
        "Test",
        Period(10, TimeUnit.Years),
        days,
        currency or EURCurrency(),
        calendar or TARGET(),
        fixed_tenor or Period(1, TimeUnit.Years),
        convention,
        day_counter or Thirty360(Convention.BondBasis),
        Euribor6M(),
    )


def _spread(other: SwapIndex) -> str:
    return SwapSpreadIndex("Spread", _swap(), other).name()


def _inflation(rate: float) -> float:
    first = Date.from_ymd(1, Month.July, 2015)
    curve = InterpolatedZeroInflationCurve(
        _TODAY,
        [first, Date.from_ymd(1, Month.July, 2025)],
        [0.02, rate],
        Frequency.Monthly,
        Actual365Fixed(),
    )
    index = EUHICP(curve)
    index.add_fixing(first, 100.0, True)
    return index.fixing(Date.from_ymd(1, Month.July, 2024))


def _cdi(rate: float) -> float:
    curve = FlatForward.from_rate(_TODAY, rate, Actual365Fixed())
    return Cdi(curve).fixing(Date.from_ymd(17, Month.September, 2015))


_CALLS: dict[str, Callable[[], object]] = {
    "conventions": lambda: [
        str(c)
        for c in (
            BusinessDayConvention.Following,
            BusinessDayConvention.ModifiedFollowing,
            BusinessDayConvention.Preceding,
            BusinessDayConvention.ModifiedPreceding,
            BusinessDayConvention.Unadjusted,
            BusinessDayConvention.HalfMonthModifiedFollowing,
            BusinessDayConvention.Nearest,
        )
    ],
    "spread same": lambda: _spread(_swap()),
    "spread fixing days": lambda: _spread(_swap(days=3)),
    "spread calendar": lambda: _spread(_swap(calendar=UnitedKingdom())),
    "spread currency": lambda: _spread(_swap(currency=USDCurrency())),
    "spread day counter": lambda: _spread(_swap(day_counter=Actual360())),
    "spread fixed tenor": lambda: _spread(_swap(fixed_tenor=Period(6, TimeUnit.Months))),
    "spread convention": lambda: _spread(_swap(convention=BusinessDayConvention.Unadjusted)),
    "rebates": lambda: RebatedExercise(BermudanExercise(_DATES), [1.0] * 3),
    "rebates of an american exercise": lambda: RebatedExercise(AmericanExercise(_DATES[0], _DATES[1]), [1.0] * 2),
    "missing rebate": lambda: RebatedExercise(BermudanExercise(_DATES), 1.0).rebate(2),
}


@pytest.mark.parametrize("name", _CASES)
def test_corner(name: str) -> None:
    case = _CASES[name]
    expected = case["expected"]
    if name in _CALLS:
        call = _CALLS[name]
    else:
        function = _cdi if name.startswith("cdi") else _inflation
        call = lambda: function(case["inputs"]["rate"])  # noqa: E731
    if isinstance(expected, str) and name != "spread same":
        with pytest.raises(LibraryException, match=f"^{re.escape(expected)}$"):
            call()
        return
    actual = call()
    if expected is None:
        assert isinstance(actual, float)
        assert not math.isfinite(actual)
    elif isinstance(expected, float):
        assert isinstance(actual, float)
        tolerance.tight(actual, expected)
    else:
        assert actual == expected


def test_rejected_spread_has_no_subscriptions_with_traceback_alive() -> None:
    tenor = Period(5, TimeUnit.Years)
    eur = EuriborSwapIsdaFixA(tenor)
    gbp = GbpLiborSwapIsdaFix(tenor)
    notifier = IndexManager().notifier(f"spread5Y {eur.day_counter().name()}")
    subjects = (eur, gbp, ObservableSettings(), notifier)
    before = [subject.observers() for subject in subjects]
    with pytest.raises(LibraryException) as error:
        SwapSpreadIndex("spread", eur, gbp)
    assert str(error.value) == "index1 fixing days (2)must be equal to index2 fixing days (0)"
    assert [subject.observers() for subject in subjects] == before
