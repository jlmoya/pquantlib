"""Tests for FourierIntegration against C++.

Reference: migration-harness/references/java/math/integrals/fourier/integration.json
Probe:     migration-harness/cpp/probes/java/math/integrals/fourier_integration_probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.integrals.fourier_integration import FourierIntegration
from pquantlib.pricingengines.vanilla import analytic_heston_engine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.testing import reference_reader, tolerance

_CASES: Final[dict[str, dict[str, Any]]] = {
    c["name"]: c for c in reference_reader.load("java/math/integrals/fourier/integration")["cases"]
}
_NULL_REAL: Final[float] = 3.4028234663852886e38

_ALGORITHMS: Final[dict[str, Callable[[], FourierIntegration]]] = {
    "gauss_laguerre": FourierIntegration.gauss_laguerre,
    "gauss_laguerre_32": lambda: FourierIntegration.gauss_laguerre(32),
    "gauss_legendre": FourierIntegration.gauss_legendre,
    "gauss_legendre_40": lambda: FourierIntegration.gauss_legendre(40),
    "gauss_chebyshev": FourierIntegration.gauss_chebyshev,
    "gauss_chebyshev_2nd": FourierIntegration.gauss_chebyshev_2nd,
    "gauss_lobatto": lambda: FourierIntegration.gauss_lobatto(None, 1e-6),
    "gauss_lobatto_relative": lambda: FourierIntegration.gauss_lobatto(1e-6, None, 5000, True),
    "gauss_kronrod": lambda: FourierIntegration.gauss_kronrod(1e-8),
    "simpson": lambda: FourierIntegration.simpson(1e-6, 12),
    "trapezoid": lambda: FourierIntegration.trapezoid(1e-5, 12),
    "discrete_simpson": FourierIntegration.discrete_simpson,
    "discrete_trapezoid": lambda: FourierIntegration.discrete_trapezoid(300),
    "exp_sinh": FourierIntegration.exp_sinh,
    "exp_sinh_4": lambda: FourierIntegration.exp_sinh(1e-4),
    "tanh_sinh": FourierIntegration.tanh_sinh,
    "tanh_sinh_4": lambda: FourierIntegration.tanh_sinh(1e-4),
}
_FUNCTIONS: Final[dict[str, Callable[[float], float]]] = {
    "decay": lambda u: math.exp(-0.7 * u) * math.cos(u),
    "gauss": lambda u: math.exp(-0.5 * u * u) / (1.0 + u * u),
    "rational": lambda u: math.cos(0.2 * u) * math.exp(-0.05 * u) / (0.25 + u * u),
}


def _check(calculate: Callable[[], float], expected: float | str) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as error:
            calculate()
        assert "error: " + str(error.value) == expected
    else:
        tolerance.tight(calculate(), expected)


@pytest.mark.parametrize("name", [n for n in _CASES if "/" in n])
def test_values_and_evaluations_match_cpp(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    integration = _ALGORITHMS[inputs["algorithm"]]()
    f = _FUNCTIONS[inputs["function"]]
    assert integration.is_adaptive_integration() is expected["adaptive"]
    calculations: dict[str, Callable[[], float]] = {
        "no bound": lambda: integration.calculate(0.7, f),
        "null bound": lambda: integration.calculate(0.7, f, _NULL_REAL),
        "bound 30": lambda: integration.calculate(0.7, f, 30.0),
        "bound 30, scaling 2.5": lambda: integration.calculate(0.7, f, lambda: 30.0, 2.5),
        "c_inf 3": lambda: integration.calculate(3.0, f),
    }
    for how, value, evaluations in expected["values"]:
        _check(calculations[how], value)
        assert integration.number_of_evaluations() == evaluations, how


def test_too_many_nodes_are_refused() -> None:
    def calculate() -> float:
        FourierIntegration.gauss_laguerre(193)
        return 0.0

    _check(calculate, _CASES["too many nodes"]["expected"])


def test_integration_limits_match_cpp() -> None:
    for c_inf, epsilon, v0, t, expected in _CASES["limits"]["expected"]:

        def calculate(c: float = c_inf, e: float = epsilon, v: float = v0, time: float = t) -> float:
            return FourierIntegration.andersen_piterbarg_integration_limit(c, e, v, time)

        _check(calculate, expected)


def test_the_engine_keeps_the_older_name() -> None:
    assert AnalyticHestonEngine.Integration is FourierIntegration
    assert analytic_heston_engine.Integration is FourierIntegration
