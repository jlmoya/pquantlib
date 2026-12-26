"""Cross-validate AbcdInterpolation against the L10-C C++ probe.

Reference: ``migration-harness/references/cluster/l10c.json`` —
``abcd_interpolation`` section.

Its ``vols`` are the INSTANTANEOUS volatility at ``times`` with the ``*_true``
parameters, whereas the interpolation fits the average (Black) one, so neither
the port nor C++ can recover ``*_true``. test_abcd_fits.py has many more fits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.abcd_interpolation import AbcdInterpolation
from pquantlib.termstructures.volatility.abcd import AbcdFunction, abcd_black_volatility
from pquantlib.testing import reference_reader, tolerance


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("cluster/l10c")


def _make() -> AbcdInterpolation:
    block = reference_reader.load("cluster/l10c")["abcd_interpolation"]
    times = np.array(block["times"], dtype=np.float64)
    vols = np.array(block["vols"], dtype=np.float64)
    # C++ probe uses a (-0.05, 0.15, 0.50, 0.16) starting point.
    return AbcdInterpolation(
        times, vols, a=-0.05, b=0.15, c=0.50, d=0.16,
    )


def test_recovers_the_cpp_fitted_parameters(cpp: dict[str, Any]) -> None:
    """Python reproduces the C++ ``AbcdInterpolation`` fit on the probe's data."""
    block = cpp["abcd_interpolation"]
    interp = _make()
    for got, key in (
        (interp.a(), "a_fitted"),
        (interp.b(), "b_fitted"),
        (interp.c(), "c_fitted"),
        (interp.d(), "d_fitted"),
    ):
        tolerance.tight(got, float(block[key]))
    tolerance.tight(interp.rms_error(), float(block["rms_error"]))
    tolerance.tight(interp.max_error(), float(block["max_error"]))


def test_pillar_recovery_at_lsq_residual_floor(cpp: dict[str, Any]) -> None:
    """``interp(t)`` at the input times reproduces C++'s ``fitted_at_pillars``."""
    block = cpp["abcd_interpolation"]
    times = [float(e) for e in block["times"]]
    interp = _make()
    for t, e in zip(times, block["fitted_at_pillars"], strict=True):
        tolerance.tight(interp(t), float(e))


def test_probe_input_is_not_reproducible_by_the_model(cpp: dict[str, Any]) -> None:
    """The residual floor here is the DATA's, not the optimiser's.

    ``vols`` is the instantaneous abcd form; the model fits the average
    (Black) vol. The gap is structural, so BOTH implementations stop at the
    same ~2.6e-3 pillar residual.
    """
    block = cpp["abcd_interpolation"]
    times = [float(e) for e in block["times"]]
    vols = [float(e) for e in block["vols"]]
    interp = _make()

    cpp_max_resid = max(
        abs(float(v_cpp) - float(v_truth))
        for v_cpp, v_truth in zip(block["fitted_at_pillars"], vols, strict=True)
    )
    py_max_resid = max(
        abs(interp(t) - float(v)) for t, v in zip(times, vols, strict=True)
    )
    assert cpp_max_resid > 1.0e-4
    tolerance.tight(py_max_resid, cpp_max_resid)


def test_abcd_function_rejects_a_c_that_is_not_positive() -> None:
    with pytest.raises(LibraryException):
        AbcdFunction(0.1, 0.1, -0.1, 0.1)
    with pytest.raises(LibraryException):
        AbcdFunction(0.1, 0.1, 0.0, 0.1)


def test_abcd_function_rejects_negative_d() -> None:
    with pytest.raises(LibraryException):
        AbcdFunction(0.1, 0.1, 0.1, -0.1)


def test_abcd_function_rejects_negative_apd() -> None:
    with pytest.raises(LibraryException):
        AbcdFunction(-1.0, 0.1, 0.1, 0.1)


def test_abcd_function_at_zero() -> None:
    """``f(0) = a + d``."""
    a, b, c, d = -0.06, 0.17, 0.54, 0.17
    tolerance.tight(AbcdFunction(a, b, c, d)(0.0), a + d)


def test_abcd_function_at_infinity_long_horizon() -> None:
    """At t -> infinity the function -> d."""
    a, b, c, d = -0.06, 0.17, 0.54, 0.17
    # t = 100 — exp(-c*t) is essentially zero.
    tolerance.tight(AbcdFunction(a, b, c, d)(100.0), d)


def test_abcd_function_negative_t_returns_zero() -> None:
    """``f(t) = 0`` for ``t < 0`` per the C++ guard."""
    tolerance.exact(AbcdFunction(0.1, 0.1, 0.1, 0.1)(-1.0), 0.0)


def test_fix_all_parameters() -> None:
    """When every parameter is fixed, the fit just evaluates the initial."""
    a, b, c, d = -0.06, 0.17, 0.54, 0.17
    times = np.array([0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
    # The data must be generated with the SAME function the model evaluates —
    # ``abcd_black_volatility``, not the instantaneous one — or the
    # residuals are not zero and this test says nothing about the fixed-param
    # short-circuit it exists to check.
    vols = np.array(
        [abcd_black_volatility(float(t), a, b, c, d) for t in times],
        dtype=np.float64,
    )
    interp = AbcdInterpolation(
        times, vols, a=a, b=b, c=c, d=d,
        a_is_fixed=True, b_is_fixed=True, c_is_fixed=True, d_is_fixed=True,
    )
    # Fitted parameters equal the initial values exactly.
    tolerance.exact(interp.a(), a)
    tolerance.exact(interp.b(), b)
    tolerance.exact(interp.c(), c)
    tolerance.exact(interp.d(), d)
    # Diagnostics: zero residuals.
    tolerance.exact(interp.rms_error(), 0.0)
    tolerance.exact(interp.max_error(), 0.0)


def test_inspectors_return_python_floats() -> None:
    interp = _make()
    assert isinstance(interp.a(), float)
    assert isinstance(interp.b(), float)
    assert isinstance(interp.c(), float)
    assert isinstance(interp.d(), float)
    assert isinstance(interp.rms_error(), float)
    assert isinstance(interp.max_error(), float)


def test_negative_times_raise() -> None:
    times = np.array([-1.0, 1.0, 2.0], dtype=np.float64)
    vols = np.array([0.1, 0.1, 0.1], dtype=np.float64)
    with pytest.raises(LibraryException, match="tMax must be > tMin"):
        AbcdInterpolation(times, vols)


def test_what_cpp_does_not_implement_raises() -> None:
    interp = _make()
    with pytest.raises(LibraryException, match="time must be non negative"):
        interp(-1.0, allow_extrapolation=True)
    with pytest.raises(LibraryException, match="Abcd primitive not implemented"):
        interp.primitive(1.0)
    with pytest.raises(LibraryException, match="Abcd derivative not implemented"):
        interp.derivative(1.0)
    with pytest.raises(LibraryException, match="Abcd secondDerivative not implemented"):
        interp.second_derivative(1.0)
    with pytest.raises(LibraryException, match="extrapolation"):
        interp.k_at(11.0, interp.x_values)
