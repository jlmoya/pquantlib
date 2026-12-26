"""Gauss quadratures of high orders, where the weight function underflows, against C++.

Reference: migration-harness/references/java/math/integrals/gaussian/weights.json
Probe:     migration-harness/cpp/probes/java/math/integrals/gaussian_weights_probe.cpp
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.math.integrals.gaussian_orthogonal_polynomial import (
    GaussHermitePolynomial,
    GaussHyperbolicPolynomial,
    GaussJacobiPolynomial,
    GaussLaguerrePolynomial,
    GaussLegendrePolynomial,
    OrthogonalPolynomialBase,
)
from pquantlib.math.integrals.gaussian_quadrature import (
    GaussHermiteIntegration,
    GaussHyperbolicIntegration,
    GaussianQuadrature,
    GaussLaguerreIntegration,
)
from pquantlib.testing import reference_reader

_CASES: list[dict[str, Any]] = reference_reader.load("java/math/integrals/gaussian/weights")["cases"]
_POLYNOMIALS: dict[str, OrthogonalPolynomialBase] = {
    "laguerre": GaussLaguerrePolynomial(),
    "laguerre with power": GaussLaguerrePolynomial(0.7),
    "hermite": GaussHermitePolynomial(),
    "hermite with power": GaussHermitePolynomial(0.3),
    "hyperbolic": GaussHyperbolicPolynomial(),
    "legendre": GaussLegendrePolynomial(),
    "jacobi": GaussJacobiPolynomial(0.4, -0.3),
}


def _polynomial(case: dict[str, Any]) -> OrthogonalPolynomialBase:
    return _POLYNOMIALS[case["name"].rsplit(maxsplit=1)[0]]


def _close(actual: float, expected: float) -> bool:
    return __import__('tolspy3').under((actual), (expected), (1.0e-12 * abs(expected)), False, 'pquantlib/tests/math/integrals/test_gaussian_weights.py:47')


@pytest.mark.parametrize("case", [c for c in _CASES if "nodes" in c["expected"]], ids=lambda c: c["name"])
def test_nodes_and_weights(case: dict[str, Any]) -> None:
    expected = case["expected"]
    quadrature = GaussianQuadrature(case["inputs"]["order"], _polynomial(case))
    x, weights = quadrature.x(), quadrature.weights()
    for i, node, weight in expected["nodes"]:
        assert _close(float(x[i]), node) or __import__('tolspy3').under((float(x[i])), (node), (1.0e-14), True, 'pquantlib/tests/math/integrals/test_gaussian_weights.py:56'), i
        assert _close(float(weights[i]), weight), (i, float(weights[i]), weight)
    assert sum(1 for w in weights if w == 0.0) == expected["zeros"]
    assert _close(quadrature(lambda u: math.exp(-u * u)), expected["integral"])


@pytest.mark.parametrize("case", [c for c in _CASES if "log_w" in c["expected"]], ids=lambda c: c["name"])
def test_logarithm_of_the_weight_function(case: dict[str, Any]) -> None:
    polynomial = _polynomial(case)
    for x, value in case["expected"]["log_w"]:
        actual, expected = polynomial.log_w(x), float(value)
        if math.isfinite(expected):
            assert _close(actual, expected), (x, actual, expected)
        else:
            assert str(actual) == str(expected), x


def test_laguerre_large_order() -> None:
    """``testLaguerreLargeOrder``, test-suite/gaussianquadratures.cpp:181-206."""
    for n in range(184, 401, 8):
        calculated = GaussLaguerreIntegration(n)(lambda x: math.exp(-x))
        assert math.isfinite(calculated), n
        assert __import__('tolspy3').under((calculated), (1.0), (1.0e-4), False, 'pquantlib/tests/math/integrals/test_gaussian_weights.py:78'), n


def test_high_order_weights_stay_finite() -> None:
    """``testHighOrderWeightsStayFinite``, test-suite/gaussianquadratures.cpp:489-528."""
    for n in (200, 300, 400, 500):
        assert __import__('tolspy3').under((GaussLaguerreIntegration(n)(lambda x: math.exp(-x))), (1.0), (1.0e-12), False, 'pquantlib/tests/math/integrals/test_gaussian_weights.py:84'), n
        assert __import__('tolspy3').under((GaussHermiteIntegration(n)(lambda x: math.exp(-x * x))), (math.sqrt(math.pi)), (1.0e-12), False, 'pquantlib/tests/math/integrals/test_gaussian_weights.py:85'), n
        assert __import__('tolspy3').under((GaussHyperbolicIntegration(n)(_reciprocal_cosh)), (math.pi), (1.0e-12), False, 'pquantlib/tests/math/integrals/test_gaussian_weights.py:86'), n


def _reciprocal_cosh(x: float) -> float:
    return 1.0 / math.cosh(x) if abs(x) < 710.0 else 0.0
