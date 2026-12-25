"""StochasticCollocationInvCDF for a lognormal and an exponential distribution, with and without a tail probability.

Reference: migration-harness/references/java/math/distributions/stochastic/collocation.json
Probe:     migration-harness/cpp/probes/java/math/distributions/stochastic_collocation_probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.randomnumbers.stochastic_collocation_inv_cdf import StochasticCollocationInvCDF
from pquantlib.testing import reference_reader, tolerance

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/math/distributions/stochastic/collocation")["cases"]
}
_TARGETS: dict[str, Callable[[float], float]] = {
    "lognormal": lambda u: math.exp(0.1 + 0.25 * InverseCumulativeNormal()(u)),
    "exponential": lambda u: -math.log(1.0 - u),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_matches_cpp(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    p_max = 0.99999 if inputs["tail"] == "max" else None
    p_min = 0.0001 if inputs["tail"] == "min" else None
    f = StochasticCollocationInvCDF(_TARGETS[inputs["target"]], inputs["order"], p_max, p_min)
    for u, e in zip(inputs["u"], expected["by_probability"], strict=True):
        tolerance.tight(f(u), e, reason=f"u={u}")
    for x, e in zip(inputs["x"], expected["by_value"], strict=True):
        tolerance.tight(f.value(x), e, reason=f"x={x}")
