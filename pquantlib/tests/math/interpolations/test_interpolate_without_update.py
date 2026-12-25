"""Factories asked for an interpolation that is not calculated yet, against C++.

``detail::interpolateWithoutUpdate`` is here the third argument of ``interpolate``.

Reference: migration-harness/references/java/math/interpolations/interpolate/without/update.json
Probe:     migration-harness/cpp/probes/java/math/interpolations/interpolate_without_update_probe.cpp
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.math.interpolations.abcd_interpolation import Abcd
from pquantlib.math.interpolations.backward_flat import BackwardFlat
from pquantlib.math.interpolations.convex_monotone_interpolation import ConvexMonotone
from pquantlib.math.interpolations.cubic_interpolation import Cubic, DerivativeApprox
from pquantlib.math.interpolations.forward_flat import ForwardFlat
from pquantlib.math.interpolations.linear import Linear
from pquantlib.math.interpolations.log_interpolation import (
    Interpolator,
    LogCubic,
    LogLinear,
    LogMixedLinearCubic,
)
from pquantlib.math.interpolations.mixed_interpolation import MixedInterpolation, MixedLinearCubic
from pquantlib.testing import reference_reader, tolerance

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c
    for c in reference_reader.load("java/math/interpolations/interpolate/without/update")["cases"]
}

_SHARED, _SPLIT = MixedInterpolation.Behavior.ShareRanges, MixedInterpolation.Behavior.SplitRanges

_FACTORIES: dict[str, Interpolator] = {
    "Linear": Linear(),
    "BackwardFlat": BackwardFlat(),
    "ForwardFlat": ForwardFlat(),
    "Cubic": Cubic(DerivativeApprox.Spline),
    "LogLinear": LogLinear(),
    "LogCubic": LogCubic(DerivativeApprox.Spline, False),
    "MixedLinearCubic/ShareRanges": MixedLinearCubic(2, _SHARED, DerivativeApprox.Spline, False),
    "MixedLinearCubic/SplitRanges": MixedLinearCubic(2, _SPLIT, DerivativeApprox.Spline, False),
    "LogMixedLinearCubic": LogMixedLinearCubic(2, _SHARED, DerivativeApprox.Spline, False),
    "ConvexMonotone": ConvexMonotone(),
    "Abcd": Abcd(-0.06, 0.17, 0.54, 0.17, False, False, False, False),
}


def test_every_case_has_a_factory() -> None:
    assert _CASES.keys() == _FACTORIES.keys()


@pytest.mark.parametrize("name", _CASES)
def test_values_before_and_after_update_match_cpp(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    interpolation = _FACTORIES[name].interpolate(np.array(inputs["x"]), np.array(inputs["y"]), False)
    # C++ has no value before the update of the last two factories
    for x, value in zip(inputs["points"], expected["before"], strict=bool(expected["before"])):
        tolerance.tight(interpolation(x), value, reason=f"before the update, x = {x}")
    interpolation.update()
    for x, value in zip(inputs["points"], expected["after"], strict=True):
        tolerance.tight(interpolation(x), value, reason=f"after the update, x = {x}")
