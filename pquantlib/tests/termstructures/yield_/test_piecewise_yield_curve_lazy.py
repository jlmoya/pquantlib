"""Piecewise yield curves asked again after their quotes, their jumps or the evaluation date have changed.

C++ probe: migration-harness/cpp/probes/v143_ts_piecewiselazy/probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.futures_rate_helper import FuturesRateHelper
from pquantlib.termstructures.yield_.piecewise_spread_yield_curve import PiecewiseSpreadYieldCurve
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount, ForwardRate, SimpleZeroYield, ZeroYield
from pquantlib.testing import tolerance
from pquantlib.testing.cpp_text import with_iso_dates
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE = load("v143/ts/piecewiselazy")
_TODAY = Date.from_ymd(15, Month.January, 2026)
_AFTER_THE_FUTURE = Date.from_ymd(1, Month.July, 2026)
_TRAITS: dict[str, Any] = {
    "discount": (Discount, None),
    "zero": (ZeroYield, None),
    "forward": (ForwardRate, BackwardFlatInterpolation),
    "simple_zero": (SimpleZeroYield, None),
}


class _Market:
    def __init__(self) -> None:
        self.quotes = [SimpleQuote(x) for x in (0.021, 0.023, 97.3, 0.030, 0.033)]
        convention = BusinessDayConvention.ModifiedFollowing
        self.helpers: list[BootstrapHelper[Any]] = [
            DepositRateHelper(q, Period(months, TimeUnit.Months), 2, TARGET(), convention, True, Actual360())
            for q, months in zip(self.quotes[:2], (1, 3), strict=True)
        ]
        # expires on June 18th, whatever the evaluation date
        self.helpers.append(
            FuturesRateHelper(
                self.quotes[2],
                Date.from_ymd(18, Month.March, 2026),
                3,
                calendar=TARGET(),
                convention=convention,
                end_of_month=True,
                day_counter=Actual360(),
            )
        )
        self.helpers += [
            SwapRateHelper(
                q,
                Period(years, TimeUnit.Years),
                TARGET(),
                Frequency.Annual,
                BusinessDayConvention.Unadjusted,
                Thirty360(Convention.BondBasis),
                Euribor(Period(6, TimeUnit.Months)),
            )
            for q, years in zip(self.quotes[3:], (2, 5), strict=True)
        ]

    def move(self, shift: float) -> None:
        for i, q in enumerate(self.quotes):
            q.set_value(q.value() + (-100.0 * shift if i == 2 else shift))


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


def _name(case: dict[str, Any]) -> str:
    return f"{case['traits']}{'/moving' if case['moving'] else ''}{'/jump' if case['jump'] else ''}"


@pytest.mark.parametrize("case", _REFERENCE["curves"], ids=_name)
def test_curve_follows_its_inputs(case: dict[str, Any]) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    market = _Market()
    settlement = TARGET().advance(_TODAY, 2, TimeUnit.Days)
    # what changes in the step "jump_moved"
    jump = SimpleQuote(0.025 if case["traits"] == "spread" else 0.995)
    if case["traits"] == "spread":
        curve: PiecewiseYieldCurve = PiecewiseSpreadYieldCurve(
            FlatForward(settlement, jump, Actual365Fixed()), market.helpers
        )
    else:
        traits, interpolator = _TRAITS[case["traits"]]
        curve = PiecewiseYieldCurve(
            traits,
            None if case["moving"] else settlement,
            market.helpers,
            Actual365Fixed(),
            TARGET() if case["moving"] else None,
            settlement_days=2 if case["moving"] else None,
            interpolator=interpolator,
            jumps=[jump] if case["jump"] else None,
            jump_dates=[Date.from_ymd(31, Month.December, 2026)] if case["jump"] else None,
        )
    curve.enable_extrapolation()
    flag = _Flag()
    curve.register_with(flag)

    def go_to(d: Date) -> None:
        settings.evaluation_date = d

    changes: dict[str, Callable[[], object]] = {
        "first": lambda: None,
        "unchanged": lambda: None,
        "quotes_moved": lambda: market.move(0.0025),
        "jump_moved": lambda: jump.set_value(0.99),
        "next_day": lambda: go_to(_TODAY + 1),
        "future_expired": lambda: go_to(_AFTER_THE_FUTURE),
        "quotes_moved_again": lambda: market.move(-0.005),
    }
    for step in case["steps"]:
        changes[step["step"]]()
        assert flag.up is step["notified"], step["step"]
        assert curve.reference_date().serial_number() == step["reference_date"]
        assert curve.max_date().serial_number() == step["max_date"]
        assert [d.serial_number() for d in curve.dates()] == step["dates"]
        for actual, expected in zip(curve.data(), step["data"], strict=True):
            tolerance.tight(actual, expected, reason=step["step"])
        for days, expected in zip((0, 10, 100, 350, 700, 2500), step["discounts"], strict=True):
            tolerance.tight(curve.discount(curve.reference_date() + days), expected, reason=step["step"])
        flag.up = False


def _refused(name: str) -> None:
    market = _Market()
    helpers = {
        "no_helpers": [],
        "same_pillar": [market.helpers[0], market.helpers[0], market.helpers[3]],
        "invalid_quote": market.helpers,
        "expired": [market.helpers[2]],
    }[name]
    curve = PiecewiseYieldCurve(Discount, None, helpers, Actual365Fixed(), TARGET(), settlement_days=2)
    if name == "invalid_quote":
        market.quotes[1].reset()
    if name == "expired":
        curve.discount(0.1)
        ObservableSettings().evaluation_date = _AFTER_THE_FUTURE
    curve.discount(1.0)


@pytest.mark.parametrize("case", _REFERENCE["errors"], ids=lambda c: c["name"])
def test_refused(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    with pytest.raises(LibraryException) as e:
        _refused(case["name"])
    assert str(e.value) == with_iso_dates(case["message"])
