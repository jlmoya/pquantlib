"""Collocating local volatility models on a market with a skew.

Probe source: migration-harness/cpp/probes/v143_experimental_clvmodels/probe.cpp
Reference:    migration-harness/references/v143/experimental/clvmodels.json
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.models.normal_clv_model import NormalCLVModel
from pquantlib.experimental.models.square_root_clv_model import SquareRootCLVModel
from pquantlib.math.constants import M_SQRT2
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.integrals.gaussian_quadrature import GaussHermiteIntegration
from pquantlib.methods.finitedifferences.utilities.gbsm_rnd_calculator import GBSMRNDCalculator
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.processes.square_root_process import SquareRootProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import (
    BlackVarianceSurface,
    Extrapolation,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/experimental/clvmodels")
_TODAY = Date(_REF["reference_date"])
_MATURITIES = [Date(d) for d in _REF["maturities"]]


def _process(extrapolate: bool) -> GeneralizedBlackScholesProcess:
    dc = Actual365Fixed()
    strikes = [40.0, 80.0, 100.0, 120.0, 200.0]
    surface = BlackVarianceSurface(
        reference_date=_TODAY,
        calendar=NullCalendar(),
        dates=[
            _TODAY + Period(6, TimeUnit.Months),
            _TODAY + Period(1, TimeUnit.Years),
            _TODAY + Period(3, TimeUnit.Years),
        ],
        strikes=strikes,
        black_vol_matrix=np.array(
            [[0.25 - 0.0006 * (k - 100.0) + 0.01 * j for j in range(3)] for k in strikes]
        ),
        day_counter=dc,
        lower_extrapolation=Extrapolation.ConstantExtrapolation,
        upper_extrapolation=Extrapolation.ConstantExtrapolation,
    )
    if extrapolate:
        surface.enable_extrapolation()
    return GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward(_TODAY, SimpleQuote(0.02), dc),
        risk_free_ts=FlatForward(_TODAY, SimpleQuote(0.05), dc),
        black_vol_ts=surface,
    )


def _check(f: Callable[[], float], expected: float | str, reason: str) -> None:
    """The value of C++, or its exception if ``expected`` is a message."""
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as error:
            f()
        # C++ prints numbers with six digits
        message = re.sub(r"\d+\.\d+", lambda number: f"{float(number[0]):g}", str(error.value))
        assert message == expected, reason
    else:
        tolerance.tight(f(), expected, reason=reason)


def _compare(model: NormalCLVModel | SquareRootCLVModel, case: dict[str, Any]) -> None:
    for i, maturity in enumerate(_MATURITIES):
        for name, points in (
            ("x", model.collocation_points_x(maturity)),
            ("y", model.collocation_points_y(maturity)),
        ):
            assert len(points) == case["order"]
            for actual, expected in zip(points, case[name][i], strict=True):
                tolerance.tight(float(actual), expected, reason=f"{name}, maturity {i}")
    g = model.g()
    for t, x, expected in case["g"]:
        _check(lambda t=t, x=x: g(t, x), expected, f"g({t}, {x})")


@pytest.mark.parametrize("case", _REF["normal"], ids=lambda c: c["name"])
def test_normal_model(case: dict[str, Any]) -> None:
    kernel = OrnsteinUhlenbeckProcess(0.5, 0.2, 0.1, 0.0)
    _compare(
        NormalCLVModel(_process(True), kernel, _MATURITIES, case["order"], case["p_max"], case["p_min"]), case
    )


@pytest.mark.parametrize("case", _REF["square_root"], ids=lambda c: c["name"])
def test_square_root_model(case: dict[str, Any]) -> None:
    kernel = SquareRootProcess(0.09, 1.0, 0.2, 0.09)
    _compare(
        SquareRootCLVModel(_process(True), kernel, _MATURITIES, case["order"], case["p_max"], case["p_min"]),
        case,
    )


def test_normal_model_takes_the_nodes_of_the_ported_quadrature() -> None:
    # Another eigenvalue solver finds nodes that differ in their last bits only, too
    # little for the comparison above.
    kernel = OrnsteinUhlenbeckProcess(0.5, 0.2, 0.1, 0.0)
    market = _process(True)
    t = market.time(_MATURITIES[0])
    nodes = M_SQRT2 * GaussHermiteIntegration(13).x()
    np.testing.assert_array_equal(
        NormalCLVModel(market, kernel, _MATURITIES, 13).collocation_points_x(_MATURITIES[0]),
        kernel.expectation_1d(0.0, kernel.x0(), t) + kernel.std_deviation_1d(0.0, kernel.x0(), t) * nodes,
    )


@pytest.mark.parametrize("case", _REF["calculator"], ids=["extrapolating", "limited"])
def test_calculator(case: dict[str, Any]) -> None:
    calculator = GBSMRNDCalculator(_process(case["extrapolate"]))
    for t, k, pdf, cdf in case["densities"]:
        _check(lambda t=t, k=k: calculator.pdf(k, t), pdf, f"pdf({k}, {t})")
        _check(lambda t=t, k=k: calculator.cdf(k, t), cdf, f"cdf({k}, {t})")
    for t, q, k in case["quantiles"]:
        _check(lambda t=t, q=q: calculator.invcdf(q, t), k, f"invcdf({q}, {t})")


@pytest.mark.parametrize(("x", "expected"), _REF["inverse_normal"])
def test_ends_of_the_inverse_normal(x: float, expected: float | str) -> None:
    _check(lambda: InverseCumulativeNormal()(x), expected, f"x = {x!r}")
