"""Numeric constants, bit for bit against ``ql/mathconstants.hpp``.

Reference: migration-harness/references/v143/math/constants.json
Probe:     migration-harness/cpp/probes/v143_math_constants/probe.cpp

A constant computed at run time can be one unit in the last place away from the
C++ literal: ``1 / sqrt(2)`` and ``sqrt(pi)`` are.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.math import constants
from pquantlib.math.distributions.cumulative_normal_distribution import (
    CumulativeNormalDistribution,
    MaddockCumulativeNormal,
)
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.models.shortrate.gaussian1d_model import Gaussian1dModel
from pquantlib.testing import reference_reader, tolerance

_CPP: dict[str, Any] = reference_reader.load("v143/math/constants")


@pytest.mark.parametrize("name", list(_CPP["constants"]))
def test_constant_is_bit_identical(name: str) -> None:
    tolerance.exact(getattr(constants, name), _CPP["constants"][name])


def test_products_are_bit_identical() -> None:
    cpp = _CPP["products"]
    tolerance.exact(constants.M_SQRT_2 * constants.M_1_SQRTPI, cpp["M_SQRT_2*M_1_SQRTPI"])
    tolerance.exact(constants.M_SQRT2 * constants.M_SQRTPI, cpp["M_SQRT2*M_SQRTPI"])
    tolerance.exact(1.0 / (constants.M_SQRT2 * constants.M_SQRTPI), cpp["1/(M_SQRT2*M_SQRTPI)"])


@pytest.mark.parametrize("case", _CPP["normal_peak"], ids=lambda c: f"sigma={c['sigma']}")
def test_normal_density_at_the_mean_is_bit_identical(case: dict[str, float]) -> None:
    # exp(0) is exactly 1, so this is the normalization factor alone.
    tolerance.exact(NormalDistribution(0.3, case["sigma"])(0.3), case["pdf"])


@pytest.mark.parametrize("case", _CPP["normal"], ids=lambda c: f"x={c['x']}")
def test_normal_functions(case: dict[str, float]) -> None:
    x = case["x"]
    cdf = CumulativeNormalDistribution()
    tolerance.tight(cdf(x), case["cdf"])
    # Relative only, because these values are far below the absolute tolerance in the tail.
    for actual, expected in (
        (NormalDistribution()(x), case["pdf"]),
        (cdf.derivative(x), case["cdf_derivative"]),
        (MaddockCumulativeNormal()(x), case["maddock_cdf"]),
    ):
        tolerance.custom(actual, expected, abs_tol=0.0, rel_tol=1e-12, reason="tail values")


@pytest.mark.parametrize("case", _CPP["polynomial_integral"], ids=lambda c: str(c["args"]))
def test_gaussian_polynomial_integral(case: dict[str, Any]) -> None:
    a, b, c, d, e, h, x0, x1 = case["args"]
    tolerance.tight(
        Gaussian1dModel.gaussian_shifted_polynomial_integral(a, b, c, d, e, h, x0, x1), case["value"]
    )
