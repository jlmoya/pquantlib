"""Tests for AbcdCalibration — Rebonato (a, b, c, d) volatility-curve fit.

# C++ parity: ql/termstructures/volatility/abcdcalibration.{hpp,cpp}
# (v1.43).

The reference (cluster/w2b.json :: abcd_calibration) has the input curve and the
result of the C++ ``AbcdCalibration::compute()``. Its ``vols`` are the
INSTANTANEOUS volatility at ``times`` with the ``*_true`` parameters, whereas the
calibration fits the average (Black) one, so neither port nor C++ can recover
``*_true``. test_abcd_fits.py has many more fits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.abcd_calibration import AbcdCalibration
from pquantlib.math.optimization.end_criteria import Type
from pquantlib.termstructures.volatility.abcd import AbcdFunction
from pquantlib.testing import reference_reader, tolerance


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("cluster/w2b")


def _make() -> AbcdCalibration:
    block = reference_reader.load("cluster/w2b")["abcd_calibration"]
    times = list(block["times"])
    vols = list(block["vols"])
    # C++ probe uses (-0.05, 0.15, 0.50, 0.16) starting point.
    calib = AbcdCalibration(times, vols, a=-0.05, b=0.15, c=0.50, d=0.16)
    calib.compute()
    return calib


# --- recovery ---------------------------------------------------------------


def test_recovers_the_cpp_fitted_parameters(cpp: dict[str, Any]) -> None:
    block = cpp["abcd_calibration"]
    calib = _make()
    for got, key in (
        (calib.a(), "a_fitted"),
        (calib.b(), "b_fitted"),
        (calib.c(), "c_fitted"),
        (calib.d(), "d_fitted"),
    ):
        tolerance.tight(got, float(block[key]))
    tolerance.tight(calib.error(), float(block["error"]))
    tolerance.tight(calib.max_error(), float(block["max_error"]))


def test_pillar_values_match_the_cpp_fitted_curve(cpp: dict[str, Any]) -> None:
    """``value(t)`` at the input times reproduces C++'s ``fitted_at_pillars``."""
    block = cpp["abcd_calibration"]
    times = [float(e) for e in block["times"]]
    calib = _make()
    for t, e in zip(times, block["fitted_at_pillars"], strict=True):
        tolerance.tight(calib.value(t), float(e))


# --- construction + validation ----------------------------------------------


def test_negative_time_fails_in_compute() -> None:
    """C++ does not check the times, so only the integral of the volatility fails."""
    calib = AbcdCalibration([1.0, -0.5, 2.0], [0.1, 0.15, 0.2])
    with pytest.raises(LibraryException, match="tMax must be > tMin"):
        calib.compute()


def test_validates_mismatched_lengths() -> None:
    with pytest.raises(LibraryException, match="mismatch between number of times"):
        AbcdCalibration([0.5, 1.0, 2.0], [0.1, 0.15])


def test_validates_initial_guess_against_abcd_constraints() -> None:
    """C++ ``AbcdMathFunction::validate`` checks (c > 0, d >= 0, a+d >= 0)."""
    # c < 0
    with pytest.raises(LibraryException, match=r"c \(-0.1\) must be positive"):
        AbcdCalibration([0.5, 1.0], [0.1, 0.15], a=-0.06, b=0.17, c=-0.1, d=0.17)
    # d < 0
    with pytest.raises(LibraryException, match=r"d \(-0.1\) must be non negative"):
        AbcdCalibration([0.5, 1.0], [0.1, 0.15], a=-0.06, b=0.17, c=0.54, d=-0.1)
    # a + d < 0
    with pytest.raises(LibraryException, match=r"a\+d \(-0.5\+0.1\) must be non negative"):
        AbcdCalibration([0.5, 1.0], [0.1, 0.15], a=-0.5, b=0.17, c=0.54, d=0.1)


# --- fixed parameters -------------------------------------------------------


def test_all_fixed_yields_initial_guess() -> None:
    """If all four params are fixed, ``compute()`` returns the initial guess."""
    times = [0.25, 0.5, 1.0, 2.0]
    vols = [0.10, 0.12, 0.15, 0.13]
    calib = AbcdCalibration(
        times, vols,
        a=-0.06, b=0.17, c=0.54, d=0.17,
        a_is_fixed=True, b_is_fixed=True, c_is_fixed=True, d_is_fixed=True,
    )
    calib.compute()
    assert calib.a() == -0.06
    assert calib.b() == 0.17
    assert calib.c() == 0.54
    assert calib.d() == 0.17
    assert calib.end_criteria() == Type.None_


def test_partial_fix_pins_only_designated_params() -> None:
    """Fixing ``d`` leaves it at the guess; others may move."""
    block = reference_reader.load("cluster/w2b")["abcd_calibration"]
    times = list(block["times"])
    vols = list(block["vols"])
    calib = AbcdCalibration(
        times, vols,
        a=-0.05, b=0.15, c=0.50, d=0.17,  # d fixed at truth
        d_is_fixed=True,
    )
    calib.compute()
    assert calib.d() == 0.17  # untouched

    # a/b/c must move, and the fit must beat the start
    baseline = AbcdCalibration(
        times, vols,
        a=-0.05, b=0.15, c=0.50, d=0.17,
        a_is_fixed=True, b_is_fixed=True, c_is_fixed=True, d_is_fixed=True,
    )
    baseline.compute()
    assert calib.error() < baseline.error()
    assert (calib.a(), calib.b(), calib.c()) != (-0.05, 0.15, 0.50)


# --- k() adjustment factor --------------------------------------------------


def test_k_returns_per_time_adjustment() -> None:
    """``k(t, vols) = vols / model(t)`` per the C++ helper."""
    block = reference_reader.load("cluster/w2b")["abcd_calibration"]
    times = list(block["times"])
    vols = list(block["vols"])
    calib = _make()
    ks = calib.k(times, vols)
    assert len(ks) == len(times)
    # k(t) = vols[i] / value(t_i) by definition (abcdcalibration.cpp:168-178).
    for t, v, k in zip(times, vols, ks, strict=True):
        tolerance.tight(k, float(v) / calib.value(float(t)))


def test_k_rejects_mismatched_lengths() -> None:
    calib = _make()
    with pytest.raises(LibraryException, match="mismatch between number of times"):
        calib.k([1.0, 2.0], [0.1])


# --- diagnostics ------------------------------------------------------------


def test_end_criteria_tells_why_the_fit_stopped() -> None:
    block = reference_reader.load("cluster/w2b")["abcd_calibration"]
    assert AbcdCalibration(block["times"], block["vols"]).end_criteria() == Type.None_
    assert _make().end_criteria() == Type.StationaryFunctionValue


def test_value_is_the_average_black_vol_not_the_instantaneous_form() -> None:
    """``value(t)`` is ``AbcdFunction(a,b,c,d).volatility(0, t, t)``.

    # C++ parity: ``AbcdCalibration::value`` (abcdcalibration.cpp:163-165)
    # returns ``abcdBlackVolatility``, which abcd.hpp:105-108 defines as
    # ``AbcdFunction(a,b,c,d).volatility(0., u, u)`` — the AVERAGE vol over
    # ``[0, t]``, and not the INSTANTANEOUS ``(a + b t) exp(-c t) + d``.
    """
    calib = _make()
    a, b, c, d = calib.a(), calib.b(), calib.c(), calib.d()
    model = AbcdFunction(a, b, c, d)
    for t in [0.1, 1.5, 4.0, 7.0]:
        tolerance.tight(calib.value(t), model.volatility(0.0, t, t))
        instantaneous = (a + b * t) * float(np.exp(-c * t)) + d
        assert abs(calib.value(t) - instantaneous) > 1e-4
