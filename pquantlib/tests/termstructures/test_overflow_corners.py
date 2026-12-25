"""Curves, fits and local volatilities where a root, a logarithm or an exponential leaves the range, against C++."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.global_bootstrap_vars import SimpleQuoteVariables
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import BlackVarianceSurface
from pquantlib.termstructures.volatility.equity_fx.local_vol_curve import LocalVolCurve
from pquantlib.termstructures.volatility.equity_fx.local_vol_surface import LocalVolSurface
from pquantlib.termstructures.volatility.equity_fx.no_except_local_vol_surface import NoExceptLocalVolSurface
from pquantlib.termstructures.yield_.fitted_bond_discount_curve import FittingMethod
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_.nonlinear_fitting_methods import (
    ExponentialSplinesFitting,
    NelsonSiegelFitting,
    SimplePolynomialFitting,
    SvenssonFitting,
)
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/termstructures/overflow/corners")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DC = Actual365Fixed()
_METHODS: dict[str, Callable[[], FittingMethod]] = {
    "nelson siegel": NelsonSiegelFitting,
    "svensson": SvenssonFitting,
    "exponential splines": lambda: ExponentialSplinesFitting(True, num_coeffs=4),
    "free exponential splines": lambda: ExponentialSplinesFitting(False, num_coeffs=3),
    "polynomial with cutoffs": lambda: SimplePolynomialFitting(
        2, True, min_cutoff_time=2.0, max_cutoff_time=5.0
    ),
}


def _check(actual: float, expected: float | None) -> None:
    if expected is None:
        assert not math.isfinite(actual)
    else:
        tolerance.tight(actual, expected)


@pytest.mark.parametrize("name", [n for n in _CASES if "method" in _CASES[n]["inputs"]])
def test_fitted_discount(name: str) -> None:
    given = _CASES[name]["inputs"]
    method = _METHODS[given["method"]]()
    for t, expected in zip((0.0, 1.0, 3.0, 10.0), _CASES[name]["expected"], strict=True):
        _check(method.discount(np.array(given["x"]), t), expected)


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("local surface")])
def test_local_vol_surface(name: str) -> None:
    given = _CASES[name]["inputs"]
    surface = LocalVolSurface(
        black_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), volatility=0.2, day_counter=_DC
        ),
        risk_free_ts=FlatForward.from_rate(_TODAY, 0.03, _DC),
        dividend_ts=FlatForward.from_rate(_TODAY, 0.01, _DC),
        underlying=100.0,
    )
    _check(surface.local_vol_at_time(given["t"], given["level"], True), _CASES[name]["expected"])


@pytest.mark.parametrize("name", [n for n in _CASES if "smile" in n])
def test_local_vol_of_a_smile(name: str) -> None:
    given, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    smile = BlackVarianceSurface(
        reference_date=_TODAY,
        calendar=NullCalendar(),
        dates=[_TODAY + 365, _TODAY + 730],
        strikes=[80.0, 100.0, 120.0],
        black_vol_matrix=np.array([[0.25, 0.24], [0.20, 0.21], [0.22, 0.23]]),
        day_counter=_DC,
    )
    rates = FlatForward.from_rate(_TODAY, 0.03, _DC), FlatForward.from_rate(_TODAY, 0.01, _DC)
    surface = (
        NoExceptLocalVolSurface(
            black_ts=smile,
            risk_free_ts=rates[0],
            dividend_ts=rates[1],
            underlying=given["spot"],
            illegal_local_vol_overwrite=0.123,
        )
        if name.startswith("safe")
        else LocalVolSurface(
            black_ts=smile, risk_free_ts=rates[0], dividend_ts=rates[1], underlying=given["spot"]
        )
    )
    if isinstance(expected, str):
        with pytest.raises(LibraryException, match=f"^{re.escape(expected)}$"):
            surface.local_vol_at_time(1.5, given["level"], True)
    else:
        _check(surface.local_vol_at_time(1.5, given["level"], True), expected)


@pytest.mark.parametrize("name", ["local curve 0", "local curve 1"])
def test_local_vol_curve(name: str) -> None:
    curve = LocalVolCurve(
        BlackVarianceCurve(
            reference_date=_TODAY,
            dates=[_TODAY + 365, _TODAY + 730],
            black_vol_curve=[0.4, 0.1],
            day_counter=_DC,
            force_monotone_variance=False,
        )
    )
    _check(curve.local_vol_at_time(_CASES[name]["inputs"]["t"], 100.0, True), _CASES[name]["expected"])


@pytest.mark.parametrize("name", ["zero curve 1", "zero curve 2"])
def test_zero_curve(name: str) -> None:
    curve = InterpolatedZeroCurve([_TODAY, _TODAY + 365, _TODAY + 730], [0.0, -300.0, -1000.0], _DC)
    _check(curve.discount(_CASES[name]["inputs"]["t"]), _CASES[name]["expected"])


def test_bootstrap_variables() -> None:
    quote = SimpleQuote(0.02)
    variables = SimpleQuoteVariables([quote], [0.01], [0.05])
    _check(float(variables.initialize(False)[0]), _CASES["guess below its bound"]["expected"])
    for x in (-1.0, 1000.0):
        variables.update(np.array([x]))
        _check(quote.value(), _CASES[f"variable {x:g}"]["expected"])


def test_discount_transform() -> None:
    traits = Discount()
    for x in (-1.0, 1000.0):
        _check(traits.transform_direct(x, 1, None), _CASES[f"discount {x:g}"]["expected"])
        _check(traits.transform_inverse(x, 1, None), _CASES[f"log discount {x:g}"]["expected"])
