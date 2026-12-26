"""The curves that are built on another one: what they take from it, and when they take it again.

Reference: ``migration-harness/cpp/probes/java/termstructures/yield/derived_curves_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.forward_spreaded_term_structure import ForwardSpreadedTermStructure
from pquantlib.termstructures.yield_.implied_term_structure import ImpliedTermStructure
from pquantlib.termstructures.yield_.interpolated_spread_discount_curve import InterpolatedSpreadDiscountCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_.piecewise_forward_spreaded_term_structure import (
    PiecewiseForwardSpreadedTermStructure,
)
from pquantlib.termstructures.yield_.piecewise_spread_yield_curve import PiecewiseSpreadYieldCurve
from pquantlib.termstructures.yield_.piecewise_zero_spreaded_term_structure import (
    PiecewiseZeroSpreadedTermStructure,
)
from pquantlib.termstructures.yield_.ultimate_forward_term_structure import UltimateForwardTermStructure
from pquantlib.termstructures.yield_.zero_spreaded_term_structure import ZeroSpreadedTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/termstructures/yield/derived/curves")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)
_SETTLEMENT = Date.from_ymd(18, Month.September, 2015)
_PREFIX = "could not notify one or more observers: "


def _in_years(n: int) -> Date:
    return _SETTLEMENT + Period(n, TimeUnit.Years)


class _LongerThanItLooks(FlatForward):
    """Has another idea of its last time than its day counter."""

    def __init__(self) -> None:
        super().__init__(reference_date=_SETTLEMENT, forward=SimpleQuote(0.03), day_counter=Actual365Fixed())

    def max_date(self) -> Date:
        return _in_years(5)

    def max_time(self) -> float:
        return 7.0


_BASES: dict[str, Callable[[], YieldTermStructure]] = {
    "zero": lambda: InterpolatedZeroCurve(
        [_SETTLEMENT, _in_years(1), _in_years(5)], [0.025, 0.028, 0.033], Actual365Fixed(), calendar=UnitedKingdom()
    ),
    "flat": lambda: FlatForward(None, SimpleQuote(0.03), Actual360(), settlement_days=2, calendar=TARGET()),
    "longer": _LongerThanItLooks,
}
_SPREAD_DATES = [_in_years(1), _in_years(3), _in_years(8)]


def _piecewise_spread(base: YieldTermStructure, quotes: list[SimpleQuote]) -> YieldTermStructure:
    return PiecewiseSpreadYieldCurve(
        base,
        [
            DepositRateHelper(
                quotes[months // 24],
                Period(months, TimeUnit.Months),
                2,
                TARGET(),
                BusinessDayConvention.Following,
                False,
                Actual360(),
            )
            for months in (6, 24)
        ],
    )


_DERIVED: dict[str, Callable[[YieldTermStructure, list[SimpleQuote]], YieldTermStructure]] = {
    "implied": lambda base, _: ImpliedTermStructure(base, _SETTLEMENT + Period(6, TimeUnit.Months)),
    "implied_moving": lambda base, _: ImpliedTermStructure(base, settlement_days=5, calendar=TARGET()),
    "forward_spreaded": lambda base, quotes: ForwardSpreadedTermStructure(base, quotes[0]),
    "zero_spreaded": lambda base, quotes: ZeroSpreadedTermStructure(
        base, quotes[0], Compounding.Compounded, Frequency.Annual
    ),
    "ultimate_forward": lambda base, quotes: UltimateForwardTermStructure(
        base, quotes[0], quotes[1], Period(2, TimeUnit.Years), 0.1
    ),
    "piecewise_zero_spreaded": lambda base, quotes: PiecewiseZeroSpreadedTermStructure(base, quotes, _SPREAD_DATES),
    "piecewise_forward_spreaded": lambda base, quotes: PiecewiseForwardSpreadedTermStructure(
        base, quotes, _SPREAD_DATES
    ),
    "spread_discount": lambda base, _: InterpolatedSpreadDiscountCurve(
        base, [_SETTLEMENT, _in_years(1), _in_years(8)], [1.0, 0.99, 0.95]
    ),
    "piecewise_spread": _piecewise_spread,
}


class _Listener:
    """What an observer sees of the curve when it is told about a change."""

    def __init__(self, curve: YieldTermStructure) -> None:
        self.curve = curve
        self.seen: set[bool] = set()

    def update(self) -> None:
        self.seen.add(self.curve.allows_extrapolation())


def _or_error(f: Callable[[], Any]) -> Any:
    try:
        return f()
    except LibraryException as e:
        message = str(e)
        while message.startswith(_PREFIX):
            message = message.removeprefix(_PREFIX)
        return message


def _state(c: YieldTermStructure) -> dict[str, Any]:
    return {
        "extrapolates": c.allows_extrapolation(),
        "reference": _or_error(lambda: c.reference_date().serial_number()),
        "max_date": _or_error(lambda: c.max_date().serial_number()),
        "max_time": _or_error(c.max_time),
        "day_counter": _or_error(lambda: c.day_counter().name()),
        "calendar": _or_error(lambda: c.calendar().name()),
        "settlement_days": _or_error(c.settlement_days),
        "within": _or_error(lambda: c.discount(1.5)),
        "beyond": _or_error(lambda: c.discount(9.25)),
    }


@pytest.mark.parametrize("case", [pytest.param(c, id=c["name"]) for c in _CASES])
def test_curve_follows_the_one_it_is_built_on(case: dict[str, Any]) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    flag: bool = case["inputs"]["extrapolates"]
    base = _BASES[case["inputs"]["base"]]()
    base.enable_extrapolation(flag)
    quotes = [SimpleQuote(x) for x in (0.001, 0.0035, 0.002)]
    curve = _DERIVED[case["inputs"]["curve"]](base, quotes)
    listener = _Listener(curve)
    curve.register_with(listener)

    def next_week() -> None:
        settings.evaluation_date = _TODAY + 7

    changes: dict[str, Callable[[], object]] = {
        "built": lambda: None,
        "base_told": lambda: base.enable_extrapolation(not flag),
        "base_moves": base.notify_observers,
        "curve_told": lambda: curve.enable_extrapolation(flag),
        "spread_moves": lambda: quotes[0].set_value(0.0015),
        "base_told_again": lambda: base.enable_extrapolation(flag),
        "next_week": next_week,
    }
    assert [s["step"] for s in case["expected"]] == list(changes)
    for step in case["expected"]:
        what = step["step"]
        listener.seen.clear()
        refused = _or_error(changes[what])
        assert (refused if isinstance(refused, str) else None) == step["refused"], what
        assert sorted(listener.seen) == step["seen"], what
        for name, value in _state(curve).items():
            if isinstance(value, float) and isinstance(step[name], float):
                tolerance.tight(value, step[name], reason=f"{what}: {name}")
            else:
                assert value == step[name], f"{what}: {name}"


def test_the_reference_is_complete() -> None:
    assert len(_CASES) == 2 * len(_BASES) * len(_DERIVED) == 54
