"""The jumps of yield and default curves: which ones count, what is refused, and what an evaluation date does to them.

Reference: migration-harness/references/java/termstructures/jumps.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.ieee import exp
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.hazard_rate_structure import HazardRateStructure
from pquantlib.termstructures.credit.interpolated_hazard_rate_curve import InterpolatedHazardRateCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: list[dict[str, Any]] = load("java/termstructures/jumps")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)


def _check(value: Any, expected: float | str, what: str) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            value()
        assert str(refused.value) == expected, what
    else:
        tight(value(), expected, reason=what)


@pytest.mark.parametrize("curve_type", ["discount", "survival"])
@pytest.mark.parametrize("case", [c for c in _CASES if "days" in c["inputs"]], ids=lambda c: c["name"])
def test_which_jumps_count(case: dict[str, Any], curve_type: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    inputs, expected = case["inputs"], case["expected"][curve_type]
    jumps: list[Quote] = [SimpleQuote(v) for v in inputs["values"]]
    jump_dates = [_TODAY + d for d in inputs["days"]]
    nodes, rates = [_TODAY, _TODAY + 3650], [0.02, 0.03]

    def curve() -> Any:
        if curve_type == "discount":
            return InterpolatedZeroCurve(
                nodes, rates, Actual365Fixed(), jumps=jumps, jump_dates=jump_dates, interpolator=LinearInterpolation
            ).discount
        return InterpolatedHazardRateCurve(
            nodes, rates, Actual365Fixed(), jumps=jumps, jump_dates=jump_dates, interpolator=LinearInterpolation
        ).survival_probability

    if isinstance(expected, str):
        _check(curve, expected, "constructor")
        return
    value = curve()
    for t, e in zip(inputs["times"], expected, strict=True):
        _check(lambda t=t: value(t), e, f"t = {t}")


class _Hazard(HazardRateStructure):
    def __init__(self, jumps: list[Quote], jump_dates: list[Date]) -> None:
        super().__init__(
            settlement_days=0,
            calendar=NullCalendar(),
            day_counter=Actual365Fixed(),
            jumps=jumps,
            jump_dates=jump_dates,
        )

    def max_date(self) -> Date:
        return Date.max_date()

    def _hazard_rate_impl(self, t: float) -> float:
        return 0.02

    def _survival_probability_impl(self, t: float) -> float:
        return exp(-0.02 * t)


@pytest.mark.parametrize("case", [c for c in _CASES if "days" not in c["inputs"]], ids=lambda c: c["name"])
def test_jumps_of_a_curve_that_moves(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    given = case["name"] == "moving/given"
    curve = _Hazard([SimpleQuote(0.98), SimpleQuote(0.96)], [_TODAY + 100, _TODAY + 40] if given else [])
    for step in case["expected"]:
        what = f"{step['days']} days later"
        ObservableSettings().evaluation_date = _TODAY + step["days"]
        assert [d.serial for d in curve.jump_dates()] == step["jump_dates"], what
        for t, e in zip(curve.jump_times(), step["jump_times"], strict=True):
            tight(t, e, reason=what)
        for t, e in zip(case["inputs"]["times"], step["survival"], strict=True):
            tight(curve.survival_probability(t), e, reason=what)


def test_jumps() -> None:
    """# C++ parity: ``testJumps``, test-suite/defaultprobabilitycurves.cpp:533-589 (v1.44.1)."""
    today = Date.from_ymd(15, Month.June, 2024)
    ObservableSettings().evaluation_date = today
    dates, rates = [today, today + 10 * 365], [0.02, 0.02]

    def ratio(jumps: list[Quote], jump_dates: list[Date], t: float) -> tuple[float, float]:
        yields = InterpolatedZeroCurve(
            dates, rates, Actual365Fixed(), jumps=jumps, jump_dates=jump_dates, interpolator=LinearInterpolation
        )
        credit = InterpolatedHazardRateCurve(
            dates, rates, Actual365Fixed(), jumps=jumps, jump_dates=jump_dates, interpolator=LinearInterpolation
        )
        bare = exp(-0.02 * t)
        return yields.discount(t) / bare, credit.survival_probability(t) / bare

    q, a, b = SimpleQuote(0.99), SimpleQuote(0.90), SimpleQuote(0.95)
    for jumps, jump_dates, t, expected in (
        ([q], [today - 30], 1.0, 1.0),
        ([q], [today], 1.0, 1.0),
        ([a, b], [today + 5 * 365, today + 365], 2.0, 0.95),
        ([q], [today + 180], 1.0, 0.99),
    ):
        y, c = ratio(list(jumps), jump_dates, t)
        # 1e-10 percent, as BOOST_CHECK_CLOSE takes it
        assert __import__('tolspy3').under((y), (expected), (1.0e-12 * min(y, expected)), False, 'pquantlib/tests/termstructures/test_jumps.py:127')
        assert __import__('tolspy3').under((c), (y), (1.0e-12 * min(c, y)), False, 'pquantlib/tests/termstructures/test_jumps.py:128')
