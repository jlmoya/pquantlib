"""Tests for ZabrInterpolation (fit + recover ZABR params)."""

from __future__ import annotations

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.zabr_formula import zabr_volatility
from pquantlib.math.interpolations.zabr_interpolation import ZabrInterpolation
from pquantlib.testing import reference_reader, tolerance

_REF = reference_reader.load("cluster/w2a")
_GAMMA_FREE = _REF["zabr_interpolation_fit_gamma_free"]
_GAMMA_FIXED = _REF["zabr_interpolation_gamma_fixed_at_one"]


# --- round-trip recovery ---------------------------------------------------


def test_zabr_interpolation_recovers_known_params_gamma_free() -> None:
    """A slice of the model itself, gamma 0.7: every fitted value of C++."""
    fit = ZabrInterpolation(
        strikes=_GAMMA_FREE["strikes"],
        volatilities=_GAMMA_FREE["input_vols"],
        t=_GAMMA_FREE["expiry"],
        forward=_GAMMA_FREE["forward"],
        alpha=0.05,
        beta=_GAMMA_FREE["beta_true"],
        nu=0.3,
        rho=0.0,
        gamma=1.0,
        beta_is_fixed=True,
        vega_weighted=False,
    )
    for name in ("alpha", "beta", "nu", "rho", "gamma"):
        tolerance.tight(getattr(fit, name)(), _GAMMA_FREE[f"{name}_fitted"], reason=name)
    tolerance.tight(fit.rms_error(), _GAMMA_FREE["rms_error"])
    tolerance.tight(fit.max_error(), _GAMMA_FREE["max_error"])
    for k, v in zip(_GAMMA_FREE["strikes"], _GAMMA_FREE["fitted_vols"], strict=True):
        tolerance.tight(fit(k), v)


def test_zabr_interpolation_gamma_fixed_at_one_matches_cpp_fit() -> None:
    """ZABR with gamma one on a SABR slice.

    ZABR at gamma=1 is not Hagan's SABR (see :mod:`zabr_formula`), so the fitted
    parameters differ from those of the slice, in C++ as well.
    """
    fit = ZabrInterpolation(
        strikes=_GAMMA_FIXED["strikes"],
        volatilities=_GAMMA_FIXED["input_vols"],
        t=_GAMMA_FIXED["expiry"],
        forward=_GAMMA_FIXED["forward"],
        alpha=0.04,
        beta=_GAMMA_FIXED["beta_true"],
        nu=0.5,
        rho=0.0,
        gamma=1.0,
        beta_is_fixed=True,
        gamma_is_fixed=True,
        vega_weighted=False,
    )
    for name in ("alpha", "beta", "nu", "rho", "gamma"):
        tolerance.tight(getattr(fit, name)(), _GAMMA_FIXED[f"zabr_{name}"], reason=name)
    tolerance.tight(fit.rms_error(), _GAMMA_FIXED["zabr_rms_error"])


def test_zabr_interpolation_value_call_matches_formula() -> None:
    """``interp.value(k)`` matches a direct ``zabr_volatility`` call at fitted params."""
    strikes = list(_GAMMA_FREE["strikes"])
    vols = list(_GAMMA_FREE["input_vols"])
    forward = _GAMMA_FREE["forward"]
    expiry = _GAMMA_FREE["expiry"]

    fit = ZabrInterpolation(
        strikes=strikes,
        volatilities=vols,
        t=expiry,
        forward=forward,
        alpha=0.05,
        beta=0.5,
        nu=0.3,
        rho=0.0,
        gamma=1.0,
        beta_is_fixed=True,
    )
    for k in (0.025, 0.045, 0.055, 0.08):
        direct = zabr_volatility(
            k, forward, expiry,
            fit.alpha(), fit.beta(), fit.nu(), fit.rho(), fit.gamma(),
        )
        tolerance.tight(fit.value(k), direct)


def test_zabr_interpolation_inspectors() -> None:
    fit = ZabrInterpolation(
        strikes=[0.03, 0.04, 0.05, 0.06, 0.07],
        volatilities=[0.25, 0.22, 0.20, 0.21, 0.23],
        t=1.0,
        forward=0.05,
        beta_is_fixed=True,
    )
    assert fit.expiry() == 1.0
    assert fit.forward() == 0.05
    assert fit.alpha() > 0.0
    assert 0.0 <= fit.beta() <= 1.0
    assert fit.nu() > 0.0
    assert -1.0 < fit.rho() < 1.0
    assert fit.gamma() > 0.0
    assert fit.rms_error() >= 0.0
    assert fit.max_error() >= 0.0


# --- restarts --------------------------------------------------------------


def test_zabr_interpolation_multi_start_does_not_worsen_rms() -> None:
    strikes = [0.025, 0.035, 0.045, 0.055, 0.065]
    forward = 0.045
    expiry = 2.0
    vols = [
        zabr_volatility(k, forward, expiry, 0.04, 0.5, 0.4, -0.1, 0.7)
        for k in strikes
    ]
    fit_single = ZabrInterpolation(
        strikes=strikes, volatilities=vols,
        t=expiry, forward=forward,
        # Bad initial guess to give multi-start room to improve.
        alpha=0.20, beta=0.5, nu=2.0, rho=0.7, gamma=1.6,
        beta_is_fixed=True,
        max_guesses=1,
    )
    fit_multi = ZabrInterpolation(
        strikes=strikes, volatilities=vols,
        t=expiry, forward=forward,
        alpha=0.20, beta=0.5, nu=2.0, rho=0.7, gamma=1.6,
        beta_is_fixed=True,
        max_guesses=10,
    )
    # Multi-start RMS must not be worse than single-start.
    assert fit_multi.rms_error() <= fit_single.rms_error() + 1e-12


# --- vega-weighted fit -----------------------------------------------------


def test_zabr_interpolation_vega_weighted_recovers_known_params() -> None:
    """Vega-weighted fit also round-trips a synthetic ZABR slice at LOOSE."""
    strikes = [0.03, 0.04, 0.05, 0.06, 0.07]
    forward = 0.05
    expiry = 3.0
    vols = [
        zabr_volatility(k, forward, expiry, 0.04, 0.5, 0.4, -0.1, 0.8)
        for k in strikes
    ]
    fit = ZabrInterpolation(
        strikes=strikes, volatilities=vols,
        t=expiry, forward=forward,
        alpha=0.05, beta=0.5, nu=0.3, rho=0.0, gamma=1.0,
        beta_is_fixed=True,
        vega_weighted=True,
    )
    tolerance.loose(fit.alpha(), 0.04)
    tolerance.loose(fit.nu(), 0.4)
    tolerance.loose(fit.rho(), -0.1)
    tolerance.loose(fit.gamma(), 0.8)


# --- fixed-parameter modes -------------------------------------------------


def test_zabr_interpolation_all_params_fixed_evaluates_at_initials() -> None:
    """When every param is fixed, the fit just evaluates residuals at initial."""
    strikes = [0.03, 0.04, 0.05]
    vols = [0.25, 0.20, 0.22]
    fit = ZabrInterpolation(
        strikes=strikes, volatilities=vols,
        t=1.0, forward=0.04,
        alpha=0.03, beta=0.5, nu=0.4, rho=0.0, gamma=1.0,
        alpha_is_fixed=True,
        beta_is_fixed=True,
        nu_is_fixed=True,
        rho_is_fixed=True,
        gamma_is_fixed=True,
    )
    tolerance.exact(fit.alpha(), 0.03)
    tolerance.exact(fit.beta(), 0.5)
    tolerance.exact(fit.nu(), 0.4)
    tolerance.exact(fit.rho(), 0.0)
    tolerance.exact(fit.gamma(), 1.0)
    assert fit.converged()


# --- input validation ------------------------------------------------------


def test_zabr_interpolation_rejects_fewer_strikes_than_free_parameters() -> None:
    with pytest.raises(LibraryException, match=r"less functions \(1\) than available variables \(5\)"):
        ZabrInterpolation(
            strikes=[0.05],
            volatilities=[0.20],
            t=1.0,
            forward=0.05,
        )


def test_zabr_interpolation_rejects_mismatched_lengths() -> None:
    with pytest.raises(LibraryException, match="same length"):
        ZabrInterpolation(
            strikes=[0.04, 0.05],
            volatilities=[0.20],
            t=1.0,
            forward=0.05,
        )


def test_zabr_interpolation_rejects_negative_expiry() -> None:
    with pytest.raises(LibraryException, match="expiry time must be positive"):
        ZabrInterpolation(
            strikes=[0.04, 0.05],
            volatilities=[0.20, 0.22],
            t=-1.0,
            forward=0.05,
        )
