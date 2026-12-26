"""ExtendedBlackVarianceCurve and SabrVolSurface on quotes that change, with the number of notifications."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.volatility.abcd_atm_vol_curve import AbcdAtmVolCurve
from pquantlib.experimental.volatility.extended_black_variance_curve import ExtendedBlackVarianceCurve
from pquantlib.experimental.volatility.sabr_vol_surface import SabrVolSurface
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_EXPECTED: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/experimental/volatility/surfaces/on/quotes")["cases"]
}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_DC: Final = Actual365Fixed()


def _years(*numbers: int) -> list[Period]:
    return [Period(n, TimeUnit.Years) for n in numbers]


class _Counter:
    def __init__(self) -> None:
        self._notified = 0

    def update(self) -> None:
        self._notified += 1

    def take(self) -> int:
        n, self._notified = self._notified, 0
        return n


def test_extended_variance_curve() -> None:
    first, second = SimpleQuote(0.20), SimpleQuote(0.25)
    curve = ExtendedBlackVarianceCurve(
        reference_date=_TODAY, dates=[_TODAY + 365, _TODAY + 730], volatilities=[first, second], day_counter=_DC
    )
    counter = _Counter()
    curve.register_with(counter)

    def state() -> dict[str, Any]:
        n = counter.take()
        variances = [curve.black_variance_at_time(t, 0.03, extrapolate=t > 2.0) for t in (0.5, 1.7, 3.0)]
        return {"notified": n, "variance": variances}

    expected = _EXPECTED["extended variance curve"]
    check([curve.min_strike(), curve.max_strike()], [expected["min_strike"], expected["max_strike"]])
    check(state(), expected["first"], "first")
    first.set_value(0.21)
    check(state(), expected["quote"], "quote")
    second.set_value(0.27)
    check(state(), expected["relinked"], "relinked")
    with pytest.raises(LibraryException, match="variance must be non-decreasing"):
        first.set_value(0.5)


class _Market:
    def __init__(self) -> None:
        curve = FlatForward.from_rate(_TODAY, 0.02, _DC)
        self.index = Euribor6M(curve)
        atm_vols = [SimpleQuote(v) for v in (0.30, 0.28, 0.26, 0.24, 0.23, 0.22)]
        self.atm = AbcdAtmVolCurve(0, TARGET(), _years(1, 2, 3, 5, 7, 10), atm_vols, day_counter=_DC)
        self.quotes = [[SimpleQuote(level + v) for v in (0.04, 0.015, 0.0, -0.005, 0.005)] for level in (0.0, 0.01)]

    def surface(self, spreads: Sequence[float], quotes: Sequence[Sequence[SimpleQuote]]) -> SabrVolSurface:
        return SabrVolSurface(self.index, self.atm, _years(1, 2), spreads, quotes)


def test_sabr_surface() -> None:
    market = _Market()
    surface = market.surface([-0.01, -0.005, 0.0, 0.005, 0.01], market.quotes)
    counter = _Counter()
    surface.register_with(counter)
    date = _TODAY + 504

    def state() -> dict[str, Any]:
        n = counter.take()
        s = surface.smile_section_at_date(date, False)
        return {
            "notified": n,
            "spreads": surface.volatility_spreads_at_date(date),
            "atm_level": s.atm_level(),
            "exercise_time": s.exercise_time(),
            "day_counter": s.day_counter().name(),
            "volatility": [s.volatility(k) for k in (0.01, 0.02, 0.03)],
        }

    limits = _EXPECTED["sabr surface"]
    check([surface.min_strike(), surface.max_strike()], [limits["min_strike"], limits["max_strike"]])
    check(state(), limits["first"], "first")
    market.quotes[0][1].set_value(0.018)
    check(state(), limits["quote"], "quote")
    check(outcome(lambda: surface.smile_section_at_date(_TODAY + 4004, True)), limits["beyond"])
    ObservableSettings().evaluation_date = _TODAY + 30
    check(state(), limits["later"], "later")


def test_sabr_surface_refuses() -> None:
    market = _Market()
    q = market.quotes
    check(outcome(lambda: market.surface([0.0], [q[0][:1], q[1][:1]])), _EXPECTED["one strike"])
    check(
        outcome(lambda: market.surface([0.0, 0.0125, 0.01, 0.02, 0.03], q)), _EXPECTED["strikes in the wrong order"]
    )
    check(
        outcome(lambda: market.surface([-0.01, -0.005, 0.0, 0.005, 0.01], [q[0], q[1][:2]])),
        _EXPECTED["too few volatilities"],
    )
