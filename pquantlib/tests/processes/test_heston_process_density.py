"""The joint density of HestonProcess against C++, part by part.

Reference: migration-harness/references/v143/processes/hestondensity.json

The upper bound of the outer integral comes from a fourth finite difference with a step of 0.01, which divides the
rounding of the characteristic function by 1e-8. C++'s own bound moves by several per cent when a parameter changes in
its last bits, and for short times it is noise. So the tests compare the parts at 1e-12, then the density for the bound
that C++ found at 1e-12, and the bound itself within the move that C++ shows.
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.processes.heston_process import HestonProcess, _IntegratedVariance
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.May, 2026)
_CASES = reference_reader.load("v143/processes/hestondensity")["cases"]


def _process(parameters: list[float]) -> HestonProcess:
    v0, kappa, theta, sigma, rho = parameters
    return HestonProcess(
        risk_free_rate=FlatForward.from_rate(_TODAY, 0.05, Actual365Fixed()),
        dividend_yield=FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed()),
        s0=SimpleQuote(100.0),
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
    )


def _name(case: dict[str, Any]) -> str:
    return f"{case['process']}-v{case['v']:.3g}-t{case['t']}"


@pytest.mark.parametrize("case", _CASES, ids=_name)
def test_characteristic_function_and_density_of_the_integral(case: dict[str, Any]) -> None:
    process = _process(case["parameters"])
    integral = _IntegratedVariance(process, process.v0, case["v"], case["t"])
    for re, im, expected_re, expected_im in case["phi"]:
        actual = integral._phi(complex(re, im))
        size = abs(complex(expected_re, expected_im))
        assert __import__('tolspy3').under((actual), (complex(expected_re, expected_im)), (1e-12 * size + 1e-14), False, 'pquantlib/tests/processes/test_heston_process_density.py:57')
    for y, expected in case["density"]:
        tolerance.tight(integral.density(y), expected)


@pytest.mark.parametrize("case", _CASES, ids=_name)
def test_joint_density_for_the_bound_of_cpp(
    case: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def bound(self: _IntegratedVariance, eps: float) -> float:
        del self
        assert eps == 1e-3
        return case["bound"]

    monkeypatch.setattr(_IntegratedVariance, "cornish_fisher_eps", bound)
    process = _process(case["parameters"])
    for x, expected in case["pdf"]:
        actual = process.pdf(x, case["v"], case["t"], 1e-4)
        if expected is None:  # NaN in C++: the root of a negative bound
            assert math.isnan(actual)
        else:
            tolerance.tight(actual, expected)


@pytest.mark.parametrize("case", [c for c in _CASES if c["t"] >= 0.5], ids=_name)
def test_bound_is_within_the_rounding_of_cpp(case: dict[str, Any]) -> None:
    process = _process(case["parameters"])
    integral = _IntegratedVariance(process, process.v0, case["v"], case["t"])
    assert __import__('tolspy3').under((integral.cornish_fisher_eps(1e-3)), (case["bound"]), (case["bound_change"]), False, 'pquantlib/tests/processes/test_heston_process_density.py:85')


def test_joint_density_for_a_negative_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    # The bound is ill-conditioned for short times: C++ gets this one on Linux. Under the integral the
    # exponential is infinite and the root is not a number.
    def bound(self: _IntegratedVariance, eps: float) -> float:
        del self, eps
        return -288.5285351127836

    monkeypatch.setattr(_IntegratedVariance, "cornish_fisher_eps", bound)
    assert math.isnan(_process([0.09, 1.0, 0.09, 0.4, -0.75]).pdf(4.3, 0.09, 0.1, 1e-4))
