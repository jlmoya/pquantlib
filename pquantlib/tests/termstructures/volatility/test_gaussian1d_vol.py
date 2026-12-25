"""Smiles and swaption volatilities of a Gaussian1d model.

Reference: ``migration-harness/cpp/probes/java/termstructures/volatility/gaussian1d_vol_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap.usd_libor_swap_isda_fix_am import UsdLiborSwapIsdaFixAm
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import Gaussian1dSwaptionEngine
from pquantlib.termstructures.volatility.gaussian1d_smile_section import Gaussian1dSmileSection
from pquantlib.termstructures.volatility.swaption.gaussian1d_swaption_volatility import (
    Gaussian1dSwaptionVolatility,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/termstructures/volatility/gaussian1d/vol")["cases"]
_TODAY = Date.from_ymd(15, Month.May, 2026)


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    before = ObservableSettings().evaluation_date
    ObservableSettings().evaluation_date = _TODAY
    yield
    ObservableSettings().evaluation_date = before


def _cases(prefix: str) -> list[dict[str, Any]]:
    return [c for c in _CASES if c["name"].startswith(prefix)]


def _curve() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.03, Actual360())


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _gsr(curve: FlatForward, horizon: float = 60.0) -> Gsr:
    return Gsr(curve, [_TODAY + _years(1), _TODAY + _years(2)], [0.01, 0.012, 0.015], 0.01, horizon)


def _index(family: str, tenor: Period, curve: FlatForward | None) -> SwapIndex:
    return (EuriborSwapIsdaFixA if family == "EuriborSwapIsdaFixA" else UsdLiborSwapIsdaFixAm)(tenor, curve)


def test_levels_match_cpp() -> None:
    curve = _curve()
    gsr = _gsr(curve)
    for c in _cases("atm_"):
        tenor = _years(c["inputs"]["tenor_years"])
        index, fixing = EuriborSwapIsdaFixA(tenor, curve), Date(c["inputs"]["expiry_serial"])
        section = Gaussian1dSmileSection(fixing, index, gsr, Actual365Fixed())
        tolerance.tight(section.atm_level(), c["expected"]["atm"])
        tolerance.tight(gsr.swap_annuity(fixing, tenor, None, 0.0, index), c["expected"]["annuity"])


def test_smile_of_an_engine_matches_cpp() -> None:
    curve = _curve()
    gsr = _gsr(curve)
    index = EuriborSwapIsdaFixA(_years(2), curve)
    engine = Gaussian1dSwaptionEngine(gsr, 64, 7.0, True, False, index.discounting_term_structure())
    fixing = index.fixing_calendar().adjust(_TODAY + _years(2))
    section = Gaussian1dSmileSection(fixing, index, gsr, Actual365Fixed(), engine)
    for c in _cases("smile_"):
        strike, expected = c["inputs"]["strike"], c["expected"]
        tolerance.tight(section.option_price(strike, 1), expected["option_call"])
        tolerance.tight(section.option_price(strike, -1), expected["option_put"])
        tolerance.tight(section.volatility(strike), expected["vol"])


@pytest.mark.parametrize("curve_name", ["model", "none", "other"])
def test_smile_without_an_engine_matches_cpp(curve_name: str) -> None:
    """The engine of the model discounts with the curve of the index if that has one."""
    curve = _curve()
    gsr = _gsr(curve, 15.0)
    curves = {"model": curve, "none": None, "other": FlatForward.from_rate(_TODAY, 0.045, Actual365Fixed())}
    for c in _cases(f"default_{curve_name}_"):
        i, expected = c["inputs"], c["expected"]
        section = Gaussian1dSmileSection(
            Date(i["fixing"]), _index(i["index"], _years(5), curves[curve_name]), gsr, Actual365Fixed()
        )
        tolerance.tight(section.atm_level(), expected["atm"])
        tolerance.tight(section.exercise_time(), expected["time"])
        tolerance.tight(section.option_price(i["strike"], 1), expected["option_call"])
        tolerance.tight(section.option_price(i["strike"], -1, 0.9), expected["option_put_09"])
        tolerance.tight(section.volatility(i["strike"]), expected["vol"])


def test_volatilities_by_date_match_cpp() -> None:
    curve = _curve()
    gsr = _gsr(curve)
    index = EuriborSwapIsdaFixA(_years(2), curve)
    engine = Gaussian1dSwaptionEngine(gsr, 64, 7.0, True, False, index.discounting_term_structure())
    surface = Gaussian1dSwaptionVolatility(
        index.fixing_calendar(), BusinessDayConvention.Following, index, Actual365Fixed(), gsr, engine
    )
    for c in _cases("swvol_"):
        i = c["inputs"]
        fixing = index.fixing_calendar().adjust(_TODAY + _years(i["expiry_period_years"]))
        tolerance.tight(surface.volatility(fixing, _years(i["tenor_years"]), i["strike"]), c["expected"]["vol"])


def test_volatilities_by_time_match_cpp() -> None:
    curve = _curve()
    gsr = _gsr(curve, 15.0)
    for c in _cases("surface_"):
        i, expected = c["inputs"], c["expected"]
        index = _index(i["index"], _years(2), curve)
        surface = Gaussian1dSwaptionVolatility(
            index.fixing_calendar(), BusinessDayConvention.Following, index, Actual365Fixed(), gsr
        )
        section = surface.smile_section(i["time"], i["length"], True)
        assert section.exercise_date().serial_number() == expected["fixing"]
        tolerance.tight(section.atm_level(), expected["atm"])
        tolerance.tight(surface.volatility(i["time"], i["length"], i["strike"]), expected["vol"])
