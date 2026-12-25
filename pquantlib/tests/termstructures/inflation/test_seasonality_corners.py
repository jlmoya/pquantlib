"""Seasonalities: factors they take, corrections at the base date, factors of zero, and inflation periods, as C++."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.inflation_index import inflation_period
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.inflation.seasonality import (
    KerkhofSeasonality,
    MultiplicativePriceSeasonality,
)
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"]
    for c in reference_reader.load("java/termstructures/inflation/seasonality/corners")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_BASE = Date.from_ymd(1, Month.July, 2015)
_START = Date.from_ymd(1, Month.January, 2015)


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


@pytest.fixture
def curve() -> InterpolatedZeroInflationCurve:
    dates = [_BASE, _BASE + Period(5, TimeUnit.Years)]
    return InterpolatedZeroInflationCurve(_TODAY, dates, [0.02, 0.03], Frequency.Monthly, Actual365Fixed())


def _same(actual: Any, expected: Any) -> None:
    if expected is None:
        assert not math.isfinite(actual)
    elif isinstance(expected, float):
        tolerance.tight(actual, expected)
    elif isinstance(expected, list):
        for a, e in zip(actual, expected, strict=True):  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
            _same(a, e)
    else:
        assert actual == expected


def _check(name: str, action: Callable[[], Any]) -> None:
    expected = _CASES[name]
    if "message" in expected:
        with pytest.raises(LibraryException, match=re.escape(expected["message"]) + "$"):
            action()
    else:
        _same(action(), expected["value"])


@pytest.mark.parametrize("frequency", list(Frequency))
def test_frequencies(frequency: Frequency, curve: InterpolatedZeroInflationCurve) -> None:
    name = str(int(frequency))
    _check("period, " + name, lambda: [d.serial_number() for d in inflation_period(_TODAY, frequency)])
    later, earlier = Date.from_ymd(20, Month.April, 2017), Date.from_ymd(20, Month.April, 2012)
    for n in (0, 1, 12, 24):
        factors = [1.0 + 0.001 * ((i % 12) * (12 - i % 12)) for i in range(n)]

        def factor_values(factors: list[float] = factors) -> list[Any]:
            s = MultiplicativePriceSeasonality(_START, frequency, factors)
            return [
                s.seasonality_factor(later),
                s.seasonality_factor(earlier),
                s.seasonality_factor(_START),
                s.is_consistent(curve),
            ]

        def corrections(factors: list[float] = factors) -> list[Any]:
            s = MultiplicativePriceSeasonality(_START, frequency, factors)
            return [s.correct_zero_rate(later, 0.02, curve), s.correct_yoy_rate(later, 0.02, curve)]

        _check(f"seasonality, {name}, {n}", factor_values)
        _check(f"correction, {name}, {n}", corrections)


_TWO_YEARS = [1.0 + 0.002 * i for i in range(24)]
_MONTHLY = _TWO_YEARS[:12]
_ZEROS = [0.0] * 12
_ALL: dict[str, Callable[[], MultiplicativePriceSeasonality]] = {
    "plain": lambda: MultiplicativePriceSeasonality(_START, Frequency.Monthly, _MONTHLY),
    "zeros": lambda: MultiplicativePriceSeasonality(_START, Frequency.Monthly, _ZEROS),
    "Kerkhof": lambda: KerkhofSeasonality(_START, _MONTHLY),
    "late Kerkhof": lambda: KerkhofSeasonality(_BASE, _MONTHLY),
    "wrong Kerkhof": lambda: KerkhofSeasonality(_START, _TWO_YEARS),
    "Kerkhof of zeros": lambda: KerkhofSeasonality(_BASE, _ZEROS),
}


@pytest.mark.parametrize("name", _ALL)
def test_corrections(name: str, curve: InterpolatedZeroInflationCurve) -> None:
    s = _ALL[name]()
    february = (Date.from_ymd(20, Month.February, y) for y in (2015, 2017))
    for d in (_BASE, _BASE + 10, *february):
        case = f"{name} {d.serial_number()}, "
        _check(case + "factor", lambda d=d: s.seasonality_factor(d))
        _check(case + "zero rate", lambda d=d: s.correct_zero_rate(d, 0.02, curve))
        _check(case + "year-on-year rate", lambda d=d: s.correct_yoy_rate(d, 0.02, curve))


def test_refused_seasonalities(curve: InterpolatedZeroInflationCurve) -> None:
    different = MultiplicativePriceSeasonality(_START, Frequency.Monthly, _TWO_YEARS)
    _check("not consistent", lambda: different.is_consistent(curve))
    _check("Kerkhof with one factor", lambda: KerkhofSeasonality(_START, [1.0]))
