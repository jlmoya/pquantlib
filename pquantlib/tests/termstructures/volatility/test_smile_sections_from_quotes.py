"""Smile sections follow the quotes they are built from, and the evaluation date."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.volatility.no_arb_sabr_interpolated_smile_section import (
    NoArbSabrInterpolatedSmileSection,
)
from pquantlib.experimental.volatility.svi_interpolated_smile_section import SviInterpolatedSmileSection
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.volatility.sabr_interpolated_smile_section import SabrInterpolatedSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.volatility.zabr_interpolated_smile_section import ZabrInterpolatedSmileSection
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_REF = load("v143/ts/smilequotes")
_TODAY = Date.from_ymd(15, Month.January, 2026)
_EXPIRY = Date.from_ymd(15, Month.July, 2027)
_STRIKES = (0.004, 0.012, 0.027, 0.03, 0.044, 0.08)


class _Market:
    def __init__(self, floating: bool, scale: float = 1.0) -> None:
        self.forward, self.atm = SimpleQuote(0.03), SimpleQuote(0.20)
        self.strikes: list[float] = []
        self.vols: list[SimpleQuote] = []
        self.floating = floating
        for k in (0.01, 0.02, 0.025, 0.03, 0.04, 0.06):
            x = k - 0.03
            v = 0.20 - 1.5 * x + 60.0 * x * x + (0.0008 if k == 0.025 else 0.0)
            self.vols.append(SimpleQuote(scale * (v - 0.20 if floating else v)))
            self.strikes.append(k - 0.03 if floating else k)

    def slice(self) -> dict[str, Any]:
        return {
            "option_date": _EXPIRY,
            "forward": self.forward,
            "strikes": self.strikes,
            "has_floating_strikes": self.floating,
            "atm_volatility": self.atm,
            "vols": self.vols,
        }

    def changes(self) -> dict[str, Callable[[], object]]:
        def volatility() -> None:
            v = self.vols[4].value()
            self.vols[4].set_value(v + 0.001 * (1.0 if v > 0.0 else -1.0))

        return {
            "start": lambda: None,
            "volatility": volatility,
            "forward": lambda: self.forward.set_value(0.0315),
            "atm": lambda: self.atm.set_value(0.21),
            "missing": lambda: self.vols[5].set_value(None),
            "date": lambda: setattr(ObservableSettings(), "evaluation_date", _TODAY + 90),
            "no_forward": lambda: self.forward.set_value(None),
        }


def _svi(m: _Market) -> SviInterpolatedSmileSection:
    return SviInterpolatedSmileSection(**m.slice())


def _no_arb_sabr(m: _Market) -> NoArbSabrInterpolatedSmileSection:
    return NoArbSabrInterpolatedSmileSection(
        **m.slice(), alpha=0.036, beta=0.5, nu=0.4, rho=-0.1,
        alpha_is_fixed=True, beta_is_fixed=True, nu_is_fixed=True, rho_is_fixed=True,
    )


def _sabr(m: _Market) -> SabrInterpolatedSmileSection:
    return SabrInterpolatedSmileSection(**m.slice(), beta=0.6, beta_is_fixed=True)


def _shifted_sabr(m: _Market) -> SabrInterpolatedSmileSection:
    return SabrInterpolatedSmileSection(
        **m.slice(), alpha=0.05, beta=0.5, nu=0.3, rho=0.1, vega_weighted=False, day_counter=Actual360(), shift=0.01
    )


def _zabr(m: _Market) -> ZabrInterpolatedSmileSection:
    return ZabrInterpolatedSmileSection(**m.slice(), beta=0.6, gamma=1.0, beta_is_fixed=True, gamma_is_fixed=True)


_FITTED: dict[str, tuple[Callable[[_Market], Any], tuple[str, ...]]] = {
    "svi": (_svi, ("a", "b", "sigma", "rho", "m")),
    "no_arb_sabr": (_no_arb_sabr, ("alpha", "beta", "nu", "rho")),
    "sabr": (_sabr, ("alpha", "beta", "nu", "rho")),
    "shifted_sabr": (_shifted_sabr, ("alpha", "beta", "nu", "rho")),
    "zabr": (_zabr, ("alpha", "beta", "nu", "rho", "gamma")),
}


def _check(f: Callable[[], float], expected: float | str) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException):
            f()
    else:
        tight(f(), expected)


def _smile(s: SmileSection, cpp: dict[str, Any]) -> None:
    tight(s.exercise_time(), cpp["exercise_time"])
    _check(s.min_strike, cpp["min_strike"])
    _check(s.max_strike, cpp["max_strike"])
    _check(s.atm_level, cpp["atm_level"])
    for k, vol, variance in zip(_STRIKES, cpp["volatilities"], cpp["variances"], strict=True):
        _check(lambda k=k: s.volatility(k), vol)
        _check(lambda k=k: s.variance(k), variance)


@pytest.mark.parametrize("strikes", ["absolute", "floating"])
@pytest.mark.parametrize("model", list(_FITTED))
def test_fitted_sections_follow_their_quotes(model: str, strikes: str, subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    build, params = _FITTED[model]
    market = _Market(strikes == "floating")
    section = build(market)
    for state, change in market.changes().items():
        change()
        cpp = _REF[model][strikes][state]
        with subtests.test(state):
            if cpp == "throws":
                with pytest.raises(LibraryException):
                    section.rms_error()
                continue
            for name, expected in zip(params, cpp["params"], strict=True):
                tight(getattr(section, name)(), expected, reason=name)
            tight(section.rms_error(), cpp["rms_error"])
            tight(section.max_error(), cpp["max_error"])
            assert section.end_criteria() == cpp["end_criteria"]
            _smile(section, cpp)


@pytest.mark.parametrize("extrapolation", ["extrapolated", "flat"])
@pytest.mark.parametrize("model", ["by_time", "by_date"])
def test_interpolated_sections_follow_their_quotes(
    model: str, extrapolation: str, subtests: pytest.Subtests
) -> None:
    ObservableSettings().evaluation_date = _TODAY
    market = _Market(False, 0.4)
    shared: dict[str, Any] = {
        "strikes": market.strikes,
        "std_devs": market.vols,
        "atm_level": market.forward,
        "flat_strike_extrapolation": extrapolation == "flat",
    }
    section = (
        InterpolatedSmileSection(exercise_date=_EXPIRY, **shared)
        if model == "by_date"
        else InterpolatedSmileSection(
            exercise_time=1.7,
            interpolator=LinearInterpolation,
            day_counter=Actual360(),
            volatility_type=VolatilityType.Normal,
            shift=0.01,
            **shared,
        )
    )
    for state, change in market.changes().items():
        change()
        with subtests.test(state):
            _smile(section, _REF[f"interpolated_{model}"][extrapolation][state])


@pytest.mark.parametrize("extrapolation", ["extrapolated", "flat"])
def test_only_interpolated_volatilities_stop_at_zero(extrapolation: str) -> None:
    market = _Market(False, 0.4)
    market.vols[5].set_value(-0.05)
    section = InterpolatedSmileSection(
        exercise_time=1.7,
        strikes=market.strikes,
        std_devs=market.vols,
        atm_level=market.forward,
        interpolator=LinearInterpolation,
        flat_strike_extrapolation=extrapolation == "flat",
    )
    _smile(section, _REF["interpolated_below_zero"][extrapolation]["start"])
