"""Polynomials that are defined by moments, with the number types that C++ has as a template argument.

Reference: ``migration-harness/cpp/probes/java/math/integrals/moment_based_polynomials_probe.cpp``.
"""

from __future__ import annotations

import decimal
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest

from pquantlib.math import ieee
from pquantlib.math.integrals.gauss_laguerre_cosine_polynomial import (
    GaussLaguerreCosinePolynomial,
    GaussLaguerreSinePolynomial,
)
from pquantlib.math.integrals.gaussian_orthogonal_polynomial import GaussLaguerrePolynomial
from pquantlib.math.integrals.moment_based_gaussian_polynomial import MomentBasedGaussianPolynomial
from pquantlib.testing.reference_reader import load
from tests.outcomes import check

_CASES = {c["name"]: c for c in load("java/math/integrals/moment/based/polynomials")["cases"]}


class _Laguerre[N: (float, Fraction, Decimal)](MomentBasedGaussianPolynomial[N]):
    def __init__(self, number: Callable[[float], N]) -> None:
        super().__init__()
        self._one: N = number(1.0)

    def moment(self, i: int) -> N:
        return self._one if i == 0 else i * self.moment(i - 1)

    def w(self, x: float) -> float:
        return ieee.exp(-x)


def _polynomial[N: (float, Fraction, Decimal)](
    inputs: dict[str, Any], number: Callable[[float], N]
) -> MomentBasedGaussianPolynomial[N]:
    if inputs["polynomial"] == "Laguerre":
        return _Laguerre(number)
    if inputs["polynomial"] == "cosine":
        return GaussLaguerreCosinePolynomial(inputs["u"], number)
    return GaussLaguerreSinePolynomial(inputs["u"], number)


@pytest.mark.parametrize(
    ("name", "number"),
    [
        (name, number)
        for name in _CASES
        # exact fractions of u = 0.3 become very long
        for number in ((float,) if name.split()[1] == "double" else (Decimal,) if "small" in name else (Fraction, Decimal))
    ],
)
def test_coefficients[N: (float, Fraction, Decimal)](name: str, number: Callable[[float], N]) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    n = inputs["n"]
    with decimal.localcontext(prec=70):
        p = _polynomial(inputs, number)
        found = {
            "mu_0": p.mu_0(),
            "w": p.w(1.3),
            "alpha": [p.alpha(i) for i in range(n)],
            "beta": [p.beta(i) for i in range(n)],
        }
    check(found, expected)


def test_moment_based_gaussian_polynomial() -> None:
    """The checks of ``testMomentBasedGaussianPolynomial`` (test-suite/gaussianquadratures.cpp)."""
    g = GaussLaguerrePolynomial()
    for p in (_Laguerre(float), _Laguerre(Fraction), _Laguerre(Decimal)):
        for i in range(10):
            assert abs(p.alpha(i) - g.alpha(i)) <= 1e-12
            if i > 0:
                assert abs(p.beta(i) - g.beta(i)) <= 1e-12
