"""The transformations of CmsMarketCalibration, and the optimizers it is used with.

``test_cms_market.py`` has the calibrations.

Reference: migration-harness/references/v143/ts/cmscalibration.json
Probe:     migration-harness/cpp/probes/v143_ts_cmscalibration/probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.math.array import Array
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import SimpleCostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.termstructures.volatility.swaption.cms_market_calibration import CmsMarketCalibration
from pquantlib.testing import reference_reader, tolerance

_REF: dict[str, Any] = reference_reader.load("v143/ts/cmscalibration")


# --- parameter transforms (pure math) ---------------------------------------


def test_beta_transform_roundtrip() -> None:
    """beta_transform_direct(inverse(b)) ≈ b for b in (0, 1)."""
    for b in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
        y = CmsMarketCalibration.beta_transform_inverse(b)
        b2 = CmsMarketCalibration.beta_transform_direct(y)
        assert __import__('tolspy3').under((b), (b2), (1e-10), True, 'pquantlib/tests/termstructures/volatility/swaption/test_cms_market_calibration.py:39'), f"roundtrip mismatch: {b} → {y} → {b2}"


def test_beta_transform_direct_clamps_to_bounds() -> None:
    """For very large |y|, beta clamps to the documented range."""
    # y = 0 → beta = 1, then clamp to 0.999999.
    assert CmsMarketCalibration.beta_transform_direct(0.0) == 0.999999
    # |y| >= 10 → 0 then clamp to 0.000001.
    assert CmsMarketCalibration.beta_transform_direct(10.0) == 0.000001
    assert CmsMarketCalibration.beta_transform_direct(-10.0) == 0.000001


def test_reversion_transform_roundtrip() -> None:
    """reversion_transform_direct(inverse(r)) == r for r >= 0."""
    for r in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0]:
        y = CmsMarketCalibration.reversion_transform_inverse(r)
        r2 = CmsMarketCalibration.reversion_transform_direct(y)
        assert __import__('tolspy3').under((r), (r2), (1e-12), True, 'pquantlib/tests/termstructures/volatility/swaption/test_cms_market_calibration.py:56'), f"roundtrip mismatch: {r} → {y} → {r2}"


def test_transformations_match_cpp() -> None:
    for name, points in _REF["transformations"].items():
        kind, direction = name.split("_")
        f = getattr(CmsMarketCalibration, f"{kind}_transform_{direction}")
        for x, expected in points:
            value = f(x)
            if isinstance(expected, str):  # infinity or NaN
                assert str(value) == expected, f"{name}({x})"
            else:
                tolerance.tight(value, expected, reason=f"{name}({x})")


# --- optimizers ---------------------------------------------------------------


def _distance(x: Array) -> Array:
    return x - np.array([0.04, 0.5, 0.4, -0.2])


def _decay(x: Array) -> Array:
    """Six points of ``a exp(-b t) + c``, with weights."""
    points = zip(
        (0.5, 1.0, 2.0, 5.0, 7.0, 10.0),
        (0.012, 0.0112, 0.0095, 0.0071, 0.0063, 0.0060),
        (1.0, 1.0, 2.0, 1.0, 0.5, 0.25),
        strict=True,
    )
    a, b, c = (float(v) for v in x)
    return np.array([math.sqrt(w) * (a * math.exp(-b * t) + c - y) for t, y, w in points])


def _cosine(x: Array) -> Array:
    return np.array([math.cos(float(x[0])) - 0.3])


_RESIDUALS: dict[str, Callable[[Array], Array]] = {
    "distance": _distance,
    "decay": _decay,
    "cosine": _cosine,
}


@pytest.mark.parametrize(
    "case", _REF["fits"], ids=lambda c: f"{c['residuals']}-{c['method']}-{c['max_iterations']}"
)
def test_optimizers_match_cpp(case: dict[str, Any]) -> None:
    n = case["max_iterations"]
    method = LevenbergMarquardt() if case["method"] == "LevenbergMarquardt" else Simplex(0.05)
    cost_function = SimpleCostFunction(_RESIDUALS[case["residuals"]])
    problem = Problem(cost_function, NoConstraint(), np.array(case["guess"]))
    end_criteria = method.minimize(problem, EndCriteria(n, n // 2, 1.0e-8, 1.0e-8, 1.0e-8))
    for actual, expected in zip(problem.current_value, case["result"], strict=True):
        tolerance.tight(float(actual), expected)
    tolerance.tight(cost_function.value(problem.current_value), case["error"])
    assert end_criteria == case["end_criteria"]
