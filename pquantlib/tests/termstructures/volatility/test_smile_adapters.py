"""Smile sections with another at-the-money level, and what observers are told, against C++."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.atm_adjusted_smile_section import AtmAdjustedSmileSection
from pquantlib.termstructures.volatility.atm_smile_section import AtmSmileSection
from pquantlib.termstructures.volatility.sabr_interpolated_smile_section import SabrInterpolatedSmileSection
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/termstructures/volatility/smile/adapters")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


class _Watcher:
    def __init__(self) -> None:
        self.count = 0
        self.action: Callable[[], None] | None = None

    def update(self) -> None:
        self.count += 1
        if self.action is not None:
            self.action()


def _section(kind: str) -> SmileSection:
    base = SabrSmileSection(forward=0.05, sabr_params=(0.04, 0.5, 0.4, -0.1), exercise_time=2.0)
    if kind == "level":
        return AtmSmileSection(base=base, atm=0.06)
    return AtmAdjustedSmileSection(base=base, atm=0.06, recenter_smile=kind == "recentered")


@pytest.mark.parametrize("name", [n for n in _CASES if "section" in _CASES[n]["inputs"]])
def test_values(name: str) -> None:
    given, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    section, strike = _section(given["section"]), given["strike"]
    actual = {
        "atm": section.atm_level(),
        "volatility": section.volatility(strike),
        "variance": section.variance(strike),
        "call": section.option_price(strike, 1, 0.9),
        "put": section.option_price(strike, -1, 0.9),
        "digital": section.digital_option_price(strike, 1, 0.9),
        "density": section.density(strike, 0.9),
        "vega": section.vega(strike, 0.9),
        "normal volatility": section.volatility(strike, VolatilityType.Normal),
    }
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        tolerance.tight(value, expected[key])


def _fitted() -> tuple[SabrInterpolatedSmileSection, SimpleQuote]:
    forward = SimpleQuote(0.03)
    section = SabrInterpolatedSmileSection(
        option_date=Date.from_ymd(16, Month.September, 2017),
        forward=forward,
        strikes=[0.01, 0.02, 0.03, 0.04, 0.06],
        vols=[SimpleQuote(v) for v in (0.25, 0.22, 0.20, 0.205, 0.22)],
        atm_volatility=SimpleQuote(0.2),
        alpha=0.04,
        beta=0.5,
        nu=0.4,
        rho=-0.1,
        beta_is_fixed=True,
    )
    return section, forward


def test_told() -> None:
    fitted, forward = _fitted()
    sections: dict[str, SmileSection] = {
        "fitted": fitted,
        "level": AtmSmileSection(base=fitted, atm=0.031),
        "adjusted": AtmAdjustedSmileSection(base=fitted, atm=0.031, recenter_smile=True),
    }
    watchers = {name: _Watcher() for name in sections}
    for name, section in sections.items():
        section.register_with(watchers[name])
    fitted.atm_level()
    forward.set_value(0.032)
    assert {name: watcher.count for name, watcher in watchers.items()} == _CASES["told"]["expected"]


def test_exercise_time_while_told() -> None:
    fitted, _ = _fitted()
    watcher = _Watcher()
    fitted.register_with(watcher)
    fitted.atm_level()
    seen = {"before": fitted.exercise_time()}

    def look() -> None:
        seen["while told"] = fitted.exercise_time()

    watcher.action = look
    ObservableSettings().evaluation_date = Date.from_ymd(16, Month.December, 2015)
    seen["after"] = fitted.exercise_time()
    expected = _CASES["exercise time"]["expected"]
    assert seen.keys() == expected.keys()
    for key, value in seen.items():
        tolerance.tight(value, expected[key])
