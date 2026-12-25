"""The two cap term volatility structures between and past their pillars, and after changes of quote and date."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_curve import CapFloorTermVolCurve
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = load("v143/ts/capfloortermvol")
_TODAY = Date.from_ymd(15, Month.January, 2026)


def _years(*n: int) -> list[Period]:
    return [Period(i, TimeUnit.Years) for i in n]


def _check(s: CapFloorTermVolSurface | CapFloorTermVolCurve, expected: dict[str, Any]) -> None:
    assert s.reference_date() == Date(expected["reference_date"])
    assert s.max_date() == Date(expected["max_date"])
    assert [d.serial_number() for d in s.option_dates()] == expected["option_dates"]
    for t, cpp in zip(s.option_times(), expected["option_times"], strict=True):
        tight(t, cpp)
    for t, k, cpp in expected["by_time"]:
        tight(s.volatility(t, k, True), cpp, reason=f"time {t}, strike {k}")
    for months, k, cpp in expected["by_tenor"]:
        tight(s.volatility(Period(months, TimeUnit.Months), k, True), cpp, reason=f"{months}M, strike {k}")
    for days, k, cpp in expected["by_date"]:
        tight(s.volatility(s.reference_date() + days, k, True), cpp, reason=f"{days} days, strike {k}")


@pytest.mark.parametrize("name", ["surface_fixed", "surface_moving", "curve_fixed", "curve_moving"])
def test_matches_cpp(name: str, subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    anchor: dict[str, Any] = {"settlement_days": 2} if name.endswith("moving") else {"reference_date": _TODAY}
    anchor |= {
        "business_day_convention": BusinessDayConvention.ModifiedFollowing,
        "option_tenors": _years(1, 2, 3, 5, 10),
        "calendar": TARGET(),
        "day_counter": Actual365Fixed(),
    }
    structure: CapFloorTermVolSurface | CapFloorTermVolCurve
    if name.startswith("surface"):
        rows: list[list[Quote]] = [
            [SimpleQuote(0.24 - 0.012 * i + 0.003 * (i * i) - 0.02 * j + 0.007 * (j * j)) for j in range(4)]
            for i in range(5)
        ]
        quote = rows[1][2]
        structure = CapFloorTermVolSurface(strikes=[0.01, 0.02, 0.04, 0.07], volatilities=rows, **anchor)
    else:
        quotes = [SimpleQuote(0.21 - 0.03 * i + 0.006 * (i * i)) for i in range(5)]
        quote = quotes[-1]
        structure = CapFloorTermVolCurve(vols=quotes, **anchor)
    assert isinstance(quote, SimpleQuote)

    expected = _REF[name]
    with subtests.test("start"):
        _check(structure, expected["start"])
    quote.set_value(0.31)
    with subtests.test("quote"):
        _check(structure, expected["quote"])
    ObservableSettings().evaluation_date = Date.from_ymd(5, Month.March, 2026)
    with subtests.test("first_date"):
        _check(structure, expected["first_date"])
    ObservableSettings().evaluation_date = Date.from_ymd(20, Month.November, 2026)
    with subtests.test("second_date"):
        _check(structure, expected["second_date"])
    quote.set_value(0.22)
    with subtests.test("second_quote"):
        _check(structure, expected["second_quote"])


def test_rejects_what_cpp_rejects() -> None:
    arguments: dict[str, tuple[list[Period], list[float] | None, int, int]] = {
        "surface_good": (_years(1, 2), [0.01, 0.02], 2, 2),
        "surface_zero_tenor": (_years(0, 2), [0.01, 0.02], 2, 2),
        "surface_equal_tenors": ([Period(1, TimeUnit.Years), Period(12, TimeUnit.Months)], [0.01, 0.02], 2, 2),
        "surface_equal_strikes": (_years(1, 2), [0.02, 0.02], 2, 2),
        "surface_rows": (_years(1, 2), [0.01, 0.02], 3, 2),
        "surface_columns": (_years(1, 2), [0.01, 0.02], 2, 3),
        "surface_one_tenor": (_years(1), [0.01, 0.02], 1, 2),
        "curve_good": (_years(1, 2), None, 2, 1),
        "curve_zero_tenor": (_years(0, 2), None, 2, 1),
        "curve_equal_tenors": ([Period(1, TimeUnit.Years), Period(12, TimeUnit.Months)], None, 2, 1),
        "curve_mismatch": (_years(1, 2), None, 3, 1),
        "curve_one_tenor": (_years(1), None, 1, 1),
    }
    assert arguments.keys() == _REF["throws"].keys()

    def build(tenors: list[Period], strikes: list[float] | None, rows: int, columns: int) -> object:
        common: dict[str, Any] = {
            "business_day_convention": BusinessDayConvention.Following,
            "option_tenors": tenors,
            "calendar": TARGET(),
            "day_counter": Actual365Fixed(),
            "reference_date": _TODAY,
        }
        if strikes is None:
            return CapFloorTermVolCurve(vols=[0.2] * rows, **common)
        return CapFloorTermVolSurface(strikes=strikes, volatilities=[[0.2] * columns] * rows, **common)

    for name, args in arguments.items():
        if _REF["throws"][name]:
            with pytest.raises(LibraryException):
                build(*args)
        else:
            build(*args)
