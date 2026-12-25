"""A zero-inflation curve solved for as a whole, against C++: where the optimizer starts and what it finds.

The curve starts from the last solution when the quotes have moved. Among the cases are
helpers that have expired and two helpers on one pillar.

Reference: migration-harness/references/java/termstructures/inflation/global/bootstrap/guess.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.termstructures.inflation.inflation_helpers import ZeroCouponInflationSwapHelper
from pquantlib.termstructures.inflation.piecewise_zero_inflation_curve import PiecewiseZeroInflationCurve
from pquantlib.termstructures.inflation.zero_inflation_traits import ZeroInflationTraits
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


class _Recorder(ZeroCouponInflationSwapHelper):
    """Keeps the values of the curve at its first valuation in each bootstrap."""

    curve: PiecewiseZeroInflationCurve | None = None
    armed = True
    guess: list[float]

    def implied_quote(self) -> float:
        if self.armed and self.curve is not None:
            self.armed = False
            self.guess = self.curve.data()
        return super().implied_quote()


@pytest.mark.parametrize(
    "case", load("java/termstructures/inflation/global/bootstrap/guess")["cases"], ids=lambda c: c["name"]
)
def test_guess_and_solution(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    ObservableSettings().evaluation_date = Date(inputs["today"])
    day_counter = Thirty360(Convention.BondBasis)
    index = EUHICP()
    for month in range(1, 13):
        index.add_fixing(Date.from_ymd(1, Month(month), 2025), 126.0 + 0.2 * month, True)
    quotes = [SimpleQuote(s["rate"]) for s in inputs["swaps"]]
    recorders = [
        _Recorder(
            quote, Period(3, TimeUnit.Months), Date(s["start"]) + Period(s["years"], TimeUnit.Years), TARGET(),
            BusinessDayConvention.ModifiedFollowing, day_counter, index,
            InterpolationType.Linear if inputs["linear"] else InterpolationType.Flat, start_date=Date(s["start"]),
        )
        for quote, s in zip(quotes, inputs["swaps"], strict=True)
    ]
    curve = PiecewiseZeroInflationCurve(
        Date(inputs["today"]), Date(inputs["base_date"]), Frequency.Monthly, day_counter, recorders, None, 1.0e-12,
        bootstrap=GlobalBootstrap(ZeroInflationTraits()),
    )
    for recorder in recorders:
        recorder.curve = curve

    for step, move in zip(case["expected"], (0.0, 0.0025, -0.0040), strict=True):
        for quote in quotes:
            quote.set_value(quote.value() + move)
        for recorder in recorders:
            recorder.armed = True
        data = curve.data()
        assert [d.serial for d in curve.dates()] == step["dates"]
        assert curve.max_date().serial == step["max_date"]
        for name, values in (("guess", recorders[-1].guess), ("data", data)):
            for i, (a, x) in enumerate(zip(values, step[name], strict=True)):
                tight(a, x, reason=f"{step['step']} {name} {i}")
