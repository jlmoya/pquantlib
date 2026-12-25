"""Volatilities of callable bonds by date and by tenor, and what they refuse, against C++.

Reference: ``migration-harness/cpp/probes/java/experimental/callablebonds/volatility_structure_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.callable_bond_constant_vol import CallableBondConstantVolatility
from pquantlib.termstructures.volatility.callable_bond_vol_structure import CallableBondVolatilityStructure
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/experimental/callablebonds/volatility/structure")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_OPTION = Date.from_ymd(29, Month.January, 2016)
_SATURDAY = Date.from_ymd(17, Month.September, 2016)


def _days(n: int) -> Period:
    return Period(n, TimeUnit.Days)


def _weeks(n: int) -> Period:
    return Period(n, TimeUnit.Weeks)


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


class _Surface(CallableBondVolatilityStructure):
    """Up to 10 years of bond tenor and strikes from 1% to 10%."""

    def __init__(self) -> None:
        super().__init__(
            reference_date=_TODAY,
            calendar=TARGET(),
            day_counter=Actual365Fixed(),
            bdc=BusinessDayConvention.ModifiedFollowing,
        )

    def max_date(self) -> Date:
        return self.reference_date() + _years(5)

    def max_bond_tenor(self) -> Period:
        return _years(10)

    def min_strike(self) -> float:
        return 0.01

    def max_strike(self) -> float:
        return 0.10

    def _smile_section_impl(self, option_time: float, bond_length: float) -> SmileSection:
        return FlatSmileSection(
            volatility=self._volatility_impl(option_time, bond_length, 0.0),
            exercise_time=option_time,
            day_counter=Actual365Fixed(),
        )

    def _volatility_impl(self, option_time: float, bond_length: float, strike: float) -> float:
        return 0.1 + option_time / 100.0 + bond_length / 1000.0 + strike


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _compare(name: str, *actual: float) -> None:
    for a, e in zip(actual, _CASES[name], strict=True):
        tolerance.exact(a, e)


@pytest.mark.parametrize(
    ("name", "option", "tenor"),
    [
        ("dates 1M", _OPTION, _months(1)),
        ("dates 3M", _OPTION, _months(3)),
        ("dates 1Y", _OPTION, _years(1)),
        ("dates 10Y", _OPTION, _years(10)),
        ("dates from a Saturday", _SATURDAY, _years(1)),
        ("dates 2W", _SATURDAY, _weeks(2)),
    ],
)
def test_volatility_by_date(name: str, option: Date, tenor: Period) -> None:
    surface = _Surface()
    _compare(
        name,
        *surface.convert_dates(option, tenor),
        surface.volatility_date(option, tenor, 0.03),
        surface.black_variance_date(option, tenor, 0.03),
        surface.smile_section(option, tenor).volatility(0.03),
    )


@pytest.mark.parametrize(
    ("name", "option", "tenor"), [("tenors 1Y 5Y", _years(1), _years(5)), ("tenors 8M 1M", _months(8), _months(1))]
)
def test_volatility_by_tenor(name: str, option: Period, tenor: Period) -> None:
    surface = _Surface()
    _compare(
        name,
        surface.volatility_tenor(option, tenor, 0.03),
        surface.black_variance_tenor(option, tenor, 0.03),
        surface.smile_section_tenor(option, tenor).volatility(0.03),
    )


def test_limits_and_extrapolation() -> None:
    surface = _Surface()
    _compare("limits", surface.max_bond_length(), surface.max_time())
    _compare(
        "extrapolated",
        surface.volatility_date(_OPTION, _years(11), 0.2, True),
        surface.volatility_date(_TODAY + _years(6), _years(1), 0.03, True),
    )


def test_constant_volatility() -> None:
    constant = CallableBondConstantVolatility(0.2, Actual365Fixed(), reference_date=_TODAY)
    _compare(
        "constant",
        *constant.convert_dates(_SATURDAY, _years(2)),
        constant.volatility_date(_SATURDAY, _years(2), 0.03),
        constant.black_variance_date(_SATURDAY, _years(2), 0.03),
        constant.max_bond_length(),
        constant.min_strike(),
        constant.max_strike(),
    )
    moving = CallableBondConstantVolatility(0.2, Actual365Fixed(), settlement_days=2, calendar=TARGET())
    _compare(
        "constant, moving",
        moving.volatility_tenor(_months(3), _years(2), 0.03),
        moving.black_variance_tenor(_months(3), _years(2), 0.03),
    )


def _constant() -> CallableBondConstantVolatility:
    return CallableBondConstantVolatility(0.2, Actual365Fixed(), reference_date=_TODAY)


_REFUSED: dict[str, Callable[[], object]] = {
    "negative tenor": lambda: _Surface().volatility_date(_OPTION, _years(-1), 0.03),
    "no tenor": lambda: _Surface().volatility_date(_OPTION, _days(0), 0.03),
    "negative tenor for a smile": lambda: _Surface().smile_section(_OPTION, _months(-3)),
    "no tenor for times": lambda: _Surface().convert_dates(_OPTION, _months(0)),
    "long tenor": lambda: _Surface().volatility_date(_OPTION, _years(11), 0.03),
    "long tenor in months": lambda: _Surface().volatility_date(_OPTION, _months(121), 0.03),
    "undecidable tenor": lambda: _Surface().volatility_date(_OPTION, _days(3652), 0.03),
    "low strike": lambda: _Surface().volatility_date(_OPTION, _years(1), 0.0012345678),
    "high strike": lambda: _Surface().volatility_date(_OPTION, _years(1), 0.2),
    "early option": lambda: _Surface().volatility_date(_TODAY - 30, _years(1), 0.03),
    "late option": lambda: _Surface().volatility_date(_TODAY + _years(6), _years(1), 0.03),
    "negative length": lambda: _Surface().volatility(1.0, -0.5, 0.03),
    "long length": lambda: _Surface().volatility(1.0, 12.3456789, 0.03),
    "tenor before strike": lambda: _Surface().volatility_date(_OPTION, _years(11), 0.2),
    "negative tenor, constant": lambda: _constant().volatility_date(_OPTION, _years(-1), 0.03),
    "long tenor, constant": lambda: _constant().volatility_date(_OPTION, _years(101), 0.03),
    "option tenor, no calendar": lambda: _constant().volatility_tenor(_months(3), _years(2), 0.03),
}


@pytest.mark.parametrize("name", [n.removeprefix("refused ") for n in _CASES if n.startswith("refused ")])
def test_refusal(name: str) -> None:
    with pytest.raises(LibraryException) as refused:
        _REFUSED[name]()
    assert str(refused.value) == _CASES[f"refused {name}"]
