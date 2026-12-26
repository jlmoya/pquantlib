"""The classes whose C++ versions take gamma, chi-squared and Student's t functions from Boost.

Reference: migration-harness/references/java/methods/finitedifferences/utilities/boost/backed/calculators.json
Probe:     migration-harness/cpp/probes/java/methods/finitedifferences/utilities/boost_backed_calculators_probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.math.gaussian_noncentral_chisquared_polynomial import (
    GaussNonCentralChiSquaredPolynomial,
)
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.experimental.models.square_root_clv_model import SquareRootCLVModel
from pquantlib.experimental.volatility.no_arb_sabr import D0Interpolator
from pquantlib.math.integrals.gaussian_quadrature import GaussianQuadrature
from pquantlib.methods.finitedifferences.utilities.cev_rnd_calculator import CEVRNDCalculator
from pquantlib.methods.finitedifferences.utilities.square_root_process_rnd_calculator import (
    SquareRootProcessRNDCalculator,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.vanilla.analytic_cev_engine import CEVCalculator
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.square_root_process import SquareRootProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c
    for c in reference_reader.load("java/methods/finitedifferences/utilities/boost/backed/calculators")[
        "cases"
    ]
}
_TODAY = Date.from_ymd(15, Month.June, 2026)

type _Function = Callable[[float], float]


@pytest.fixture(autouse=True)
def evaluation_date() -> Iterator[None]:
    settings = ObservableSettings()
    previous = settings.evaluation_date
    settings.evaluation_date = _TODAY
    try:
        yield
    finally:
        settings.evaluation_date = previous


class _Comparison:
    """Collects what differs from C++ by more than the tolerance."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.inputs: dict[str, Any] = case["inputs"]
        self.expected: dict[str, Any] = case["expected"]
        self.compared: set[str] = set()
        self.different: list[str] = []

    def values(self, what: str, actual: Sequence[float], *, rel: float = 1.0e-12) -> None:
        self.compared.add(what)
        expected = np.atleast_1d(np.array(self.expected[what], dtype=object))
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            if e is None or e == "failure":
                equal = math.isnan(a)
            else:
                assert isinstance(e, float | int)
                equal = __import__('tolspy3').under((a), (e), (max(rel * abs(e), 1.0e-14)), False, 'pquantlib/tests/methods/finitedifferences/utilities/test_boost_backed_calculators.py:82')
            if not equal:
                self.different.append(f"{what}[{i}]: {a}, C++ {e}")

    def function(self, what: str, argument: str, f: _Function) -> None:
        self.values(what, [f(x) for x in self.inputs[argument]])


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual365Fixed())


def _square_root(c: _Comparison) -> None:
    calculator, t = SquareRootProcessRNDCalculator(*c.inputs["p"]), c.inputs["t"]
    c.function("pdf", "x", lambda x: calculator.pdf(x, t))
    c.function("cdf", "x", lambda x: calculator.cdf(x, t))
    c.function("invcdf", "u", lambda u: calculator.invcdf(u, t))


def _stationary(c: _Comparison) -> None:
    calculator = SquareRootProcessRNDCalculator(*c.inputs["p"])
    c.function("pdf", "x", calculator.stationary_pdf)
    c.function("cdf", "x", calculator.stationary_cdf)
    c.function("invcdf", "u", calculator.stationary_invcdf)


def _cev(c: _Comparison) -> None:
    calculator, values, t = CEVRNDCalculator(*c.inputs["p"]), CEVCalculator(*c.inputs["p"]), c.inputs["t"]

    def inverse(u: float) -> float:
        try:
            return calculator.invcdf(u, t)
        except LibraryException:
            return math.nan

    c.values("mass", [calculator.mass_at_zero(t)])
    c.function("pdf", "x", lambda f: calculator.pdf(f, t))
    c.function("cdf", "x", lambda f: calculator.cdf(f, t))
    c.function("call", "x", lambda f: values.value(OptionType.Call, f, t))
    c.function("put", "x", lambda f: values.value(OptionType.Put, f, t))
    c.function("invcdf", "u", inverse)


def _absorption(c: _Comparison) -> None:
    c.values("value", [D0Interpolator(*c.inputs["p"])()])


def _polynomial(c: _Comparison) -> None:
    polynomial = GaussNonCentralChiSquaredPolynomial(*c.inputs["p"])
    c.function("w", "x", polynomial.w)
    c.values("moments", [polynomial.moment(i) for i in range(16)])
    quadrature = GaussianQuadrature(6, polynomial)
    c.values("nodes", list(quadrature.x()))
    c.values("weights", list(quadrature.weights()))


def _copula(c: _Comparison) -> None:
    policy = TCopulaPolicy(c.inputs["weights"], c.inputs["orders"])
    c.function("z", "x", policy.cumulative_z)
    c.function("density", "x", lambda x: policy.density([x, 0.7 - x]))
    c.function("y0", "x", lambda x: policy.cumulative_y(x, 0))
    c.function("y1", "x", lambda x: policy.cumulative_y(x, 1))
    c.function("inverse_z", "u", policy.inverse_cumulative_z)
    c.function("inverse_0", "u", lambda u: policy.inverse_cumulative_density(u, 0))
    c.function("inverse_1", "u", lambda u: policy.inverse_cumulative_density(u, 1))
    c.values("inverse_y0", [policy.inverse_cumulative_y(u, 0) for u in (0.05, 0.3, 0.8, 0.99)])


def _heston(c: _Comparison) -> None:
    v0, kappa, theta, sigma, rho = c.inputs["p"]
    process = HestonProcess(
        risk_free_rate=_flat(0.05),
        dividend_yield=_flat(0.02),
        s0=SimpleQuote(100.0),
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
    )
    points = zip(c.inputs["x"], c.inputs["v"], strict=True)
    # The integration bound comes from a fourth derivative by finite differences. C++'s own densities move by up to
    # 2.2e-10 of their value when one input changes in its last bit.
    c.values("pdf", [process.pdf(x, v, c.inputs["t"], 1.0e-4) for x, v in points], rel=3.0e-10)


def _clv(c: _Comparison) -> None:
    process = GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=_flat(0.02),
        risk_free_ts=_flat(0.05),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), day_counter=Actual365Fixed(), volatility=0.2
        ),
    )
    kernel = SquareRootProcess(*c.inputs["p"])
    maturity = _TODAY + 180
    plain = SquareRootCLVModel(process, kernel, [maturity], 5)
    clipped = SquareRootCLVModel(process, kernel, [maturity], 5, 1.0 - 1.0e-5, 1.0e-3)
    c.values("x", list(plain.collocation_points_x(maturity)))
    c.values("y", list(plain.collocation_points_y(maturity)))
    c.values("clipped_x", list(clipped.collocation_points_x(maturity)))
    c.values("clipped_y", list(clipped.collocation_points_y(maturity)))


_KINDS: dict[str, Callable[[_Comparison], None]] = {
    "square_root": _square_root,
    "stationary": _stationary,
    "cev": _cev,
    "absorption": _absorption,
    "polynomial": _polynomial,
    "copula": _copula,
    "heston": _heston,
    "clv": _clv,
}


@pytest.mark.parametrize("name", list(_CASES))
def test_matches_cpp(name: str) -> None:
    comparison = _Comparison(_CASES[name])
    _KINDS[comparison.inputs["kind"]](comparison)
    assert comparison.compared == set(comparison.expected)
    assert not comparison.different, "\n".join(comparison.different)
