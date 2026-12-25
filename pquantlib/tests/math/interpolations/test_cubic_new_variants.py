"""The harmonic cubics and the splines that minimise the overshooting against C++.

Reference: migration-harness/references/java/math/interpolations/cubic/new/variants.json
Probe:     migration-harness/cpp/probes/java/math/interpolations/cubic_new_variants_probe.cpp
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.math.array import Array
from pquantlib.math.interpolations.cubic_interpolation import (
    CubicInterpolationBaseImpl,
    CubicSplineOvershootingMinimization1,
    CubicSplineOvershootingMinimization2,
    HarmonicCubic,
)
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.log_interpolation import HarmonicLogCubic
from pquantlib.testing import reference_reader, tolerance

_CASES: list[dict[str, Any]] = reference_reader.load("java/math/interpolations/cubic/new/variants")["cases"]

_SCHEMES: dict[str, Callable[[Array, Array], Interpolation]] = {
    "Harmonic": HarmonicCubic,
    "SplineOM1": CubicSplineOvershootingMinimization1,
    "SplineOM2": CubicSplineOvershootingMinimization2,
    "HarmonicLog": HarmonicLogCubic,
}


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_variant_matches_cpp(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    cubic = _SCHEMES[inputs["scheme"]](np.array(inputs["x"]), np.array(inputs["y"]))
    cubic.update()
    computed: dict[str, list[float]] = {
        "value": [cubic(x) for x in inputs["at"]],
        "derivative": [cubic.derivative(x) for x in inputs["at"]],
        "second_derivative": [cubic.second_derivative(x) for x in inputs["at"]],
    }
    if isinstance(cubic, CubicInterpolationBaseImpl):
        computed["primitive"] = [cubic.primitive(x) for x in inputs["at"]]
        computed["a"] = list(cubic.a_coefficients())
        computed["b"] = list(cubic.b_coefficients())
        computed["c"] = list(cubic.c_coefficients())
    assert computed.keys() == expected.keys()
    for key, values in expected.items():
        assert len(computed[key]) == len(values), key
        for i, value in enumerate(values):
            tolerance.tight(computed[key][i], value, reason=f"{key}[{i}]")
