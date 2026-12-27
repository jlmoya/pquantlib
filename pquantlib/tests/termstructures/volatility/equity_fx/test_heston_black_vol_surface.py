"""HestonBlackVolSurface, cross-validated against C++ v1.44.1.

Reference: migration-harness/references/v143/eqfx/hestonblackvol.json
Probe:     migration-harness/cpp/probes/v143_eqfx_hestonblackvol/probe.cpp

Why each cell has its own limit: the surface is an implied vol, a Heston price
inverted through Black, so an error of the price is divided by the vega:

    |d(vol)| = |d(price)| / vega

which is small at the money (vega ~ 20 for a 100-forward) and
unbounded in the far wings, where vega vanishes exponentially. In the wings
the last bit of an input moves the volatility of C++ by up to 1.5e-10 at
``t = 0.25, K = 160`` and by 1.6e-2 at ``K = 250``.

A cell can exceed the tight tolerance only within both its measured C++
movement and its price budget divided by vega. The informative count
excludes cells whose price budget implies more than 10% error in vol.
"""

from __future__ import annotations

import math
import re
from functools import partial
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_formula import black_formula_vol_derivative
from pquantlib.pricingengines.vanilla.analytic_heston_engine import (
    AnalyticHestonEngine,
    ComplexLogFormula,
    Integration,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.heston_black_vol_surface import (
    HestonBlackVolSurface,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month

_REF = reference_reader.load("v143/eqfx/hestonblackvol")

_DC = Actual365Fixed()
_REF_DATE = Date.from_ymd(15, Month.June, 2026)
_R = 0.04
_Q = 0.02
_SPOT = 100.0

# In the wings the last bit of an input moves the prices of C++ by up to 8.3e-15.
_PRICE_ABS_TOL = 9e-15
# Largest absolute changes in informative wing vols when moving one input
# by one ulp in QuantLib v1.44.1 (hestonblackvolsurface.cpp:83-114).
_VOL_MOVEMENT = {
    "feller_ok": {
        "t0p05_k120": 3.2e-11,
        "t0p05_k160": 3e-4,
        "t0p05_k250": 1e-4,
        "t0p25_k160": 1.5e-10,
        "t1p0_k250": 2e-11,
    },
    "feller_violated": {
        "t0p05_k120": 1.6e-11,
        "t0p25_k160": 2.5e-11,
        "t0p25_k250": 7.6e-5,
        "t1p0_k250": 1e-12,
    },
}
# A cell whose derived vol budget is worse than 10% of the vol tests nothing.
_UNINFORMATIVE = 0.10
# At least this many of the 35 cells per case must stay informative.
_MIN_INFORMATIVE = 32

_TIMES: list[tuple[str, float]] = [
    ("t0p05", 0.05),
    ("t0p25", 0.25),
    ("t1p0", 1.0),
    ("t3p0", 3.0),
    ("t10p0", 10.0),
]
_STRIKES: list[tuple[str, float]] = [
    ("k40", 40.0),
    ("k60", 60.0),
    ("k80", 80.0),
    ("k100", 100.0),
    ("k120", 120.0),
    ("k160", 160.0),
    ("k250", 250.0),
]

# (v0, kappa, theta, sigma, rho) — mirrors the probe.
_CASES: dict[str, tuple[float, float, float, float, float]] = {
    "feller_ok": (0.04, 2.5, 0.05, 0.4, -0.6),
    "feller_violated": (0.06, 0.5, 0.04, 0.6, -0.75),
}


def _model(case: str) -> HestonModel:
    v0, kappa, theta, sigma, rho = _CASES[case]
    risk_free = FlatForward.from_rate(
        _REF_DATE, _R, _DC, Compounding.Continuous, Frequency.Annual
    )
    dividend = FlatForward.from_rate(
        _REF_DATE, _Q, _DC, Compounding.Continuous, Frequency.Annual
    )
    process = HestonProcess(
        risk_free_rate=risk_free,
        dividend_yield=dividend,
        s0=SimpleQuote(_SPOT),
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
    )
    return HestonModel(process)


def _surface(case: str) -> HestonBlackVolSurface:
    return HestonBlackVolSurface(_model(case))


def _vol_budget(t: float, strike: float, reference_vol: float) -> float:
    """What an error of ``_PRICE_ABS_TOL`` in the price makes in the vol at this (t, K): |dp| / vega."""
    discount = math.exp(-_R * t)
    forward = _SPOT * math.exp(-_Q * t) / discount
    vega = black_formula_vol_derivative(
        strike, forward, reference_vol * math.sqrt(t), t, discount
    )
    if vega <= 0.0:
        return math.inf
    return _PRICE_ABS_TOL / vega


@pytest.mark.parametrize("case", list(_CASES))
def test_accessors(case: str) -> None:
    surface = _surface(case)
    expected = _REF[case]
    assert surface.reference_date().serial_number() == expected["reference_date"]
    tolerance.exact(surface.min_strike(), expected["min_strike"])
    tolerance.exact(surface.max_strike(), expected["max_strike"])
    assert surface.max_date() == Date.max_date()


@pytest.mark.parametrize("case", list(_CASES))
def test_atm_level(case: str) -> None:
    """The forward — pure discounting."""
    surface = _surface(case)
    expected = _REF[case]["atm_level"]
    for t_label, t in _TIMES:
        tolerance.tight(surface.atm_level(t), expected[t_label])


def _check_surface_grid(case: str, kind: str) -> None:
    surface = _surface(case)
    expected: dict[str, Any] = _REF[case][kind]
    vols: dict[str, Any] = _REF[case]["vol"]
    informative = 0
    for t_label, t in _TIMES:
        for k_label, strike in _STRIKES:
            key = f"{t_label}_{k_label}"
            reference_vol = float(vols[key])
            want = float(expected[key])
            got = (
                surface.black_vol_at_time(t, strike, extrapolate=True)
                if kind == "vol"
                else surface.black_variance_at_time(t, strike, extrapolate=True)
            )
            vol_budget = _vol_budget(t, strike, reference_vol)
            # variance = vol^2 * t, so d(var) = 2 * vol * t * d(vol).
            budget = vol_budget if kind == "vol" else 2.0 * reference_vol * t * vol_budget
            if vol_budget / max(reference_vol, 1e-300) > _UNINFORMATIVE:
                continue
            informative += 1
            move = _VOL_MOVEMENT[case].get(key, 0.0)
            if kind == "variance":
                # The largest change in t * vol² is t * ((vol + move)² - vol²).
                move *= t * (2.0 * reference_vol + move)
            limit = max(1e-14, 1e-12 * abs(want), min(budget, move))
            assert abs(got - want) <= limit, (
                f"{case}/{kind}/{key}: got {got!r}, want {want!r}, "
                f"limit {limit!r}, derived budget {budget!r}"
            )
    assert informative >= _MIN_INFORMATIVE, (
        f"{case}/{kind}: only {informative} of "
        f"{len(_TIMES) * len(_STRIKES)} cells were informative; the derived "
        "budget has swallowed the grid"
    )


@pytest.mark.parametrize("case", list(_CASES))
def test_black_vol_grid(case: str) -> None:
    _check_surface_grid(case, "vol")


@pytest.mark.parametrize("case", list(_CASES))
def test_black_variance_grid(case: str) -> None:
    _check_surface_grid(case, "variance")


@pytest.mark.parametrize("case", list(_CASES))
def test_variance_is_vol_squared_times_t(case: str) -> None:
    """Self-consistency: ``blackVarianceImpl = squared(blackVolImpl) * t``."""
    surface = _surface(case)
    for _, t in _TIMES:
        for _, strike in _STRIKES:
            vol = surface.black_vol_at_time(t, strike, extrapolate=True)
            variance = surface.black_variance_at_time(t, strike, extrapolate=True)
            tolerance.tight(variance, vol * vol * t)


def test_far_wing_falls_back_to_sqrt_theta() -> None:
    """The ``npv <= 0`` branch, pinned where C++ takes it too.

    At t = 0.05, K = 40 the Feller-satisfying model's put price underflows in
    both implementations, and both return sqrt(theta) exactly.
    """
    theta = float(_REF["feller_ok"]["theta"])
    expected = float(_REF["feller_ok"]["vol"]["t0p05_k40"])
    tolerance.exact(expected, math.sqrt(theta))
    surface = _surface("feller_ok")
    tolerance.exact(
        surface.black_vol_at_time(0.05, 40.0, extrapolate=True), math.sqrt(theta)
    )


def test_option_type_switches_at_the_forward_not_the_spot() -> None:
    """With r > q the forward is above spot, so K = 100 prices as a Put.

    The switch is not directly observable from the surface, so this asserts
    the property that makes it matter: the surface reproduces C++ at K = 100
    for every maturity, where forward > spot = 100 and a spot-based switch
    would price the other option.
    """
    surface = _surface("feller_ok")
    expected = _REF["feller_ok"]["vol"]
    for t_label, t in _TIMES:
        assert surface.atm_level(t) > _SPOT
        tolerance.tight(surface.black_vol_at_time(t, 100.0, extrapolate=True), float(expected[f"{t_label}_k100"]))


_AT_ZERO: dict[str, Any] = {
    c["name"]: c
    for c in reference_reader.load("java/termstructures/volatility/equityfx/heston/black/vol/surface")["cases"]
}


@pytest.mark.parametrize("name", list(_AT_ZERO))
def test_at_time_zero(name: str) -> None:
    """Zero divided by zero is not a number, as in C++, and the Black formula refuses it."""
    given = _AT_ZERO[name]["inputs"]
    reference_date = Date.from_ymd(3, Month.October, 2016)
    process = HestonProcess(
        risk_free_rate=FlatForward.from_rate(reference_date, 0.08, _DC),
        dividend_yield=FlatForward.from_rate(reference_date, 0.03, _DC),
        s0=SimpleQuote(100.0),
        v0=0.06,
        kappa=1.0,
        theta=given["theta"],
        sigma=0.4,
        rho=-0.75,
    )
    model = HestonModel(process)
    formula, rule = ComplexLogFormula[given["formula"]], Integration.gauss_laguerre(128)
    surface = HestonBlackVolSurface(model, formula, rule)
    engine = AnalyticHestonEngine.with_integration(model, formula, rule)
    for strike, vol, price in _AT_ZERO[name]["expected"]:
        payoff = PlainVanillaPayoff(OptionType.Call, strike)
        for expected, actual in (
            (vol, partial(surface.black_vol_at_time, 0.0, strike)),
            (price, partial(engine.price_vanilla_payoff, payoff=payoff, maturity=0.0)),
        ):
            if isinstance(expected, str):
                with pytest.raises(LibraryException, match=re.escape(expected)):
                    actual()
            else:
                tolerance.tight(actual(), expected)


@pytest.mark.parametrize(
    ("formula", "rule"),
    [
        (ComplexLogFormula.AngledContour, Integration.gauss_laguerre(64)),
        (ComplexLogFormula.AndersenPiterbarg, Integration.discrete_trapezoid(64)),
        (ComplexLogFormula.Gatheral, Integration.gauss_laguerre(64)),
    ],
)
def test_a_row_has_the_variances_of_its_strikes(formula: ComplexLogFormula, rule: Integration) -> None:
    surface = HestonBlackVolSurface(_model("feller_violated"), formula, rule)
    strikes = np.array([k for _, k in _STRIKES])
    for t in (0.05, 1.0, 1.0, 3.0):
        expected = [surface.black_variance_at_time(t, k, True) for k in strikes.tolist()]
        assert surface.black_variances_at_time(t, strikes, True).tolist() == expected
