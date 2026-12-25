"""AbcdCalibration and AbcdInterpolation with free parameters against C++.

Reference: migration-harness/references/v143/ts/abcdfit.json
Probe:     migration-harness/cpp/probes/v143_ts_abcdfit/probe.cpp
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.abcd_calibration import AbcdCalibration
from pquantlib.math.interpolations.abcd_interpolation import AbcdInterpolation
from pquantlib.math.optimization.conjugate_gradient import ConjugateGradient
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.testing import reference_reader, tolerance

_REFERENCE: dict[str, Any] = reference_reader.load("v143/ts/abcdfit")

_OPTIMIZERS: dict[str, Callable[[], OptimizationMethod | None]] = {
    "": lambda: None,
    "LevenbergMarquardt": lambda: LevenbergMarquardt(1.0e-12, 1.0e-12, 1.0e-12),
    "LevenbergMarquardt, own Jacobian": lambda: LevenbergMarquardt(1.0e-8, 1.0e-8, 1.0e-8, True),
    "Simplex": lambda: Simplex(0.1),
    "ConjugateGradient": ConjugateGradient,
}


def _arguments(case: dict[str, Any]) -> tuple[Any, ...]:
    n = case["max_iterations"]
    end_criteria = EndCriteria(n, n // 2, 1.0e-9, 1.0e-9, 1.0e-9) if n > 0 else None
    fixed = [bool(f) for f in case["fixed"]]
    optimizer = _OPTIMIZERS[case["optimizer"]]()
    return (*case["start"], *fixed, case["vega_weighted"], end_criteria, optimizer)


def _id(case: dict[str, Any]) -> str:
    vega = " vega weighted" if case["vega_weighted"] else ""
    return f"{case['curve']}: {case['name']}{vega} {case['max_iterations'] or ''}".strip()


@pytest.mark.parametrize("case", _REFERENCE["calibrations"], ids=_id)
def test_calibration_matches_cpp(case: dict[str, Any]) -> None:
    if "throws" in case:
        with pytest.raises(LibraryException) as caught:
            _errors_of_a_fit(case)
        _same_message(caught.value, case["throws"])
        return
    calibration = AbcdCalibration(case["times"], case["vols"], *_arguments(case))
    calibration.compute()
    computed: dict[str, Any] = {
        "fitted": [calibration.a(), calibration.b(), calibration.c(), calibration.d()],
        "error": calibration.error(),
        "max_error": calibration.max_error(),
        "errors": calibration.errors(),
        "k": calibration.k(case["times"], case["vols"]),
        "values": [calibration.value(t) for t in _REFERENCE["points"]],
    }
    assert int(calibration.end_criteria()) == case["end_criteria"]
    _same(computed, case)


def _errors_of_a_fit(case: dict[str, Any]) -> list[float]:
    calibration = AbcdCalibration(case["times"], case["vols"], *_arguments(case))
    calibration.compute()
    return calibration.errors()


@pytest.mark.parametrize("case", _REFERENCE["interpolations"], ids=_id)
def test_interpolation_matches_cpp(case: dict[str, Any]) -> None:
    times, vols = np.array(case["times"]), np.array(case["vols"])
    if "throws" in case:
        with pytest.raises(LibraryException) as caught:
            AbcdInterpolation(times, vols, *_arguments(case)).update()
        _same_message(caught.value, case["throws"])
        return
    interpolation = AbcdInterpolation(times, vols, *_arguments(case))
    _same_state(interpolation, times, case["first"])
    interpolation.update()
    _same_state(interpolation, times, case["second"])


def _same_state(interpolation: AbcdInterpolation, times: np.ndarray, expected: dict[str, Any]) -> None:
    points = [float(t) for t in _REFERENCE["points"]]
    computed: dict[str, Any] = {
        "fitted": [interpolation.a(), interpolation.b(), interpolation.c(), interpolation.d()],
        "rms_error": interpolation.rms_error(),
        "max_error": interpolation.max_error(),
        "k": interpolation.k(),
        "k_at_points": [
            interpolation.k_at(min(max(t, float(times[0])), float(times[-1])), times) for t in points
        ],
        "values": [interpolation(t, allow_extrapolation=True) for t in points],
    }
    assert int(interpolation.end_criteria()) == expected["end_criteria"]
    _same(computed, expected)


def _same(computed: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in computed.items():
        values, cpp = np.atleast_1d(value), np.atleast_1d(np.array(expected[key], dtype=np.float64))
        assert values.shape == cpp.shape, key
        for i, (a, e) in enumerate(zip(values.tolist(), cpp.tolist(), strict=True)):
            if np.isfinite(e):
                tolerance.tight(a, e, reason=f"{key}[{i}]")
            else:
                np.testing.assert_equal(a, e, err_msg=f"{key}[{i}]")


def _same_message(error: LibraryException, expected: str) -> None:
    """Compare what is left of the messages without the numbers, which C++ prints with six digits."""
    words = [[w for w in m.split() if not any(c.isdigit() for c in w)] for m in (str(error), expected)]
    assert words[0] == words[1]
