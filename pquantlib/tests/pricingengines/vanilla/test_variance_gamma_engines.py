"""The variance gamma engine and the two FFT engines against C++.

Reference: migration-harness/references/v143/pe/variancegamma.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.variancegamma.variance_gamma_process import VarianceGammaProcess
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_variance_gamma_engine import VarianceGammaEngine
from pquantlib.pricingengines.vanilla.fft_engine import FFTEngine
from pquantlib.pricingengines.vanilla.fft_vanilla_engine import FFTVanillaEngine
from pquantlib.pricingengines.vanilla.fft_variance_gamma_engine import FFTVarianceGammaEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.January, 2026)
_REF: dict[str, Any] = reference_reader.load("v143/pe/variancegamma")


def _groups(engine: str) -> list[tuple[str, float]]:
    return sorted({(c["process"], c["parameter"]) for c in _REF["prices"] if c["engine"] == engine})


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual360())


def _variance_gamma(name: str) -> VarianceGammaProcess:
    spot, q, r, sigma, nu, theta = _REF["processes"][name]
    return VarianceGammaProcess(SimpleQuote(spot), _flat(q), _flat(r), sigma, nu, theta)


def _fft_engine(name: str, spacing: float) -> FFTEngine:
    if name != "black":
        return FFTVarianceGammaEngine(_variance_gamma(name), spacing)
    volatility = BlackConstantVol(
        reference_date=_TODAY, calendar=NullCalendar(), volatility=0.25, day_counter=Actual360()
    )
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0), dividend_ts=_flat(0.02), risk_free_ts=_flat(0.05), black_vol_ts=volatility
    )
    return FFTVanillaEngine(process, spacing)


def _cases(engine: str, group: tuple[str, float]) -> list[tuple[VanillaOption, dict[str, Any]]]:
    return [
        (
            VanillaOption(
                PlainVanillaPayoff(OptionType[c["type"]], c["strike"]), EuropeanExercise(_TODAY + c["days"])
            ),
            c,
        )
        for c in _REF["prices"]
        if c["engine"] == engine and (c["process"], c["parameter"]) == group
    ]


def _check(option: VanillaOption, case: dict[str, Any], spot: float) -> None:
    where = f"{case['type']}, strike {case['strike']}, {case['days']} days"
    if case["npv"] is None:
        with pytest.raises(LibraryException) as error:
            option.npv()
        assert str(error.value) == case["error"], where
    elif case["engine"] == "analytic":
        tolerance.tight(option.npv(), case["npv"], reason=where)
    else:
        # The transform adds up terms that are as large as the spot. For a spot of 6000 C++ on Linux is up to 3.6e-12
        # away from C++ on macOS; for a spot of 100 it moves by 8.5e-14 when an input changes in the last bit.
        tolerance.custom(
            option.npv(), case["npv"], abs_tol=4e-12 if spot > 100.0 else 9e-14, rel_tol=1e-12, reason=where
        )


@pytest.mark.parametrize("group", _groups("analytic"), ids=str)
def test_analytic_engine_matches_cpp(group: tuple[str, float]) -> None:
    name, accuracy = group
    engine = VarianceGammaEngine(_variance_gamma(name), accuracy)
    cases = _cases("analytic", group)
    assert len(cases) == 20
    for option, case in cases:
        option.set_pricing_engine(engine)
        _check(option, case, _REF["processes"][name][0])


@pytest.mark.parametrize("group", _groups("fft"), ids=str)
def test_fft_engines_match_cpp(group: tuple[str, float]) -> None:
    name, spacing = group
    engine = _fft_engine(name, spacing)
    cases = _cases("fft", group)
    assert len(cases) == 20
    engine.precalculate([option for option, _ in cases])
    for option, case in cases:
        option.set_pricing_engine(engine)
        _check(option, case, 6000.0 if case["strike"] > 1000.0 else 100.0)


def test_strike_outside_the_transform_is_refused() -> None:
    options = [
        VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), EuropeanExercise(_TODAY + 360))
        for strike in (100.0, 0.0001)
    ]
    with pytest.raises(LibraryException) as error:
        _fft_engine("black", 0.01).precalculate(options)
    # C++ prints the range with six digits
    where = _REF["strike_out_of_range"]["error"].split(": ")[1]
    assert str(error.value).endswith(f": {where}")


def test_accuracy_must_be_positive() -> None:
    with pytest.raises(LibraryException) as error:
        VarianceGammaEngine(_variance_gamma("long"), 0.0)
    assert str(error.value) == _REF["no_accuracy"]["error"]
