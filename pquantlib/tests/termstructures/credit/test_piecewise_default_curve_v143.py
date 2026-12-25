"""PiecewiseDefaultCurve against C++ while quotes, discount curve, jumps and evaluation date change."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.log_interpolation import LogCubicNaturalSpline
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.default_probability_helpers import SpreadCdsHelper
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import DefaultDensity, HazardRate, SurvivalProbability
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.cpp_text import with_iso_dates
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = load("v143/credit/piecewise")
_TODAY = Date.from_ymd(12, Month.February, 2026)
_LATER = Date.from_ymd(23, Month.March, 2026)
_TRAITS = {
    "hazard_rate": (HazardRate, None),
    "survival": (SurvivalProbability, None),
    "density": (DefaultDensity, None),
    "survival_spline": (SurvivalProbability, LogCubicNaturalSpline),
}


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


def _check(curve: PiecewiseDefaultCurve, flag: _Flag, expected: dict[str, Any], where: str) -> None:
    assert flag.up == expected["notified"], where
    flag.up = False
    if "error" in expected:
        with pytest.raises(LibraryException) as e:
            curve.dates()
        assert str(e.value) == with_iso_dates(expected["error"]), where
        return
    assert [d.serial for d in curve.dates()] == expected["dates"], where
    assert curve.max_date().serial == expected["max_date"], where
    assert curve.reference_date().serial == expected["reference"], where
    assert curve.nodes() == list(zip(curve.dates(), curve.data(), strict=True))
    for name, actual in (("times", curve.times()), ("data", curve.data())):
        for i, (a, x) in enumerate(zip(actual, expected[name], strict=True)):
            tight(a, x, reason=f"{where} {name} {i}")
    for t, values in zip((0.1, 1.0, 2.5, 6.0, 9.0), expected["values"], strict=True):
        actual = (curve.survival_probability(t), curve.hazard_rate(t), curve.default_density(t))
        for a, x in zip(actual, values, strict=True):
            tight(a, x, reason=f"{where} t = {t}")


@pytest.mark.parametrize(
    "case", _REF["curves"], ids=lambda c: f"{c['name']}{'-moving' * c['moving']}{'-jumps' * c['jumps']}"
)
def test_curve_follows_its_market(case: dict[str, Any]) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    rate = SimpleQuote(0.03)
    discount = FlatForward.with_settlement_days(0, NullCalendar(), rate, Actual365Fixed())
    quotes = [SimpleQuote(x) for x in (0.0060, 0.0085, 0.0110, 0.0125, 0.0135)]
    helpers = [
        SpreadCdsHelper(
            quote, Period(years, TimeUnit.Years), 1, WeekendsOnly(), Frequency.Quarterly,
            BusinessDayConvention.Following, DateGeneration.CDS2015, Actual360(), 0.4, discount, True, True, None,
            Actual360(include_last_day=True),
        )
        for quote, years in zip(quotes, (1, 3, 5, 7, 10), strict=True)
    ]
    jump = SimpleQuote(0.998)
    jumps: list[Quote] | None = [jump] if case["jumps"] else None
    jump_dates = [Date.from_ymd(1, Month.July, 2027)] if case["jumps"] else None
    traits, interpolator = _TRAITS[case["name"]]
    if case["moving"]:
        curve = PiecewiseDefaultCurve.with_settlement_days(
            traits, 2, WeekendsOnly(), helpers, Actual365Fixed(), interpolator, jumps=jumps, jump_dates=jump_dates
        )
    else:
        curve = PiecewiseDefaultCurve(
            traits, _TODAY, helpers, Actual365Fixed(), None, interpolator, jumps=jumps, jump_dates=jump_dates
        )
    flag = _Flag()
    curve.register_with(flag)
    changes = {
        "built": lambda: None,
        "quote": lambda: quotes[2].set_value(0.0115),
        "rate": lambda: rate.set_value(0.05),
        "jump": lambda: jump.set_value(0.996),
        "bad quote": lambda: quotes[3].set_value(-0.5),
        "good quote": lambda: quotes[3].set_value(0.0127),
        "date": lambda: setattr(settings, "evaluation_date", _LATER),
        "quote later": lambda: quotes[0].set_value(0.0040),
    }
    for step in case["steps"]:
        changes[step["step"]]()
        _check(curve, flag, step, step["step"])


def test_curve_without_helpers() -> None:
    with pytest.raises(LibraryException, match=_REF["empty"]):
        PiecewiseDefaultCurve(HazardRate, _TODAY, [], Actual365Fixed())
