"""NoArbSabrInterpolation fit recovery (W6-A).

The no-arb SABR fit evaluates the Doust terminal-density model per
strike, so it is materially more expensive than the SABR/SVI fits. We
exercise the well-determined sub-problem (fix beta + rho, free alpha +
nu — the standard market convention for no-arb SABR fitting) and
confirm synthetic-parameter recovery. The unweighted fit and harder
cases are in ``test_xabr_fits_cpp.py``.
"""

from __future__ import annotations

from pquantlib.experimental.volatility.no_arb_sabr import no_arb_sabr_volatility
from pquantlib.experimental.volatility.no_arb_sabr_interpolation import (
    NoArbSabrInterpolation,
)
from pquantlib.testing import tolerance

# Doust figure-3 generating parameters.
_TAU = 1.0
_BETA = 0.5
_ALPHA = 0.026
_RHO = -0.1
_NU = 0.4
_FWD = 0.0488


def _synthetic_slice() -> tuple[list[float], list[float]]:
    strikes = [0.03, 0.0488, 0.07, 0.09]
    vols = [
        no_arb_sabr_volatility(k, _FWD, _TAU, _ALPHA, _BETA, _NU, _RHO)
        for k in strikes
    ]
    return strikes, vols


def test_fit_recovers_alpha_nu_beta_rho_fixed() -> None:
    """Fix beta + rho, recover alpha + nu from a synthetic slice.

    The alpha/nu sub-problem is well-determined, so the first start
    recovers the generating params.
    """
    strikes, vols = _synthetic_slice()
    fit = NoArbSabrInterpolation(
        strikes, vols, _TAU, _FWD,
        alpha=0.03, beta=_BETA, nu=0.5, rho=_RHO,
        beta_is_fixed=True, rho_is_fixed=True,
    )
    assert fit.converged()
    # v1.44.1 noarbsabrinterpolation.hpp:204,227 defaults to vega weighting.
    # Moving each input vol by one ulp either way gives C++ RMS 2.88429e-12 to
    # 2.88774e-12, |Δalpha| <= 7.502e-13, |Δnu| <= 1.651e-10 and max error 2.618e-11.
    tolerance.tight(fit.rms_error(), 2.8868551472147182e-12)
    tolerance.tight(fit.alpha(), 0.026000000000750124)
    tolerance.tight(fit.nu(), 0.39999999983500439)
    assert fit.rms_error() < 3e-12
    tolerance.custom(fit.alpha(), _ALPHA, abs_tol=8e-13, rel_tol=0.0, reason="C++ is off by 7.5e-13")
    tolerance.custom(fit.nu(), _NU, abs_tol=2e-10, rel_tol=0.0, reason="C++ is off by 1.7e-10")
    # beta / rho pinned at their fixed values.
    tolerance.exact(fit.beta(), _BETA)
    tolerance.exact(fit.rho(), _RHO)


def test_fit_recovers_vols() -> None:
    """Fitted slice reproduces the input market vols."""
    strikes, vols = _synthetic_slice()
    fit = NoArbSabrInterpolation(
        strikes, vols, _TAU, _FWD,
        alpha=0.03, beta=_BETA, nu=0.5, rho=_RHO,
        beta_is_fixed=True, rho_is_fixed=True,
    )
    for k, v in zip(strikes, vols, strict=True):
        tolerance.custom(fit.value(k), v, abs_tol=3e-11, rel_tol=0.0, reason="C++ is off by up to 2.6e-11")


def test_fit_all_fixed_is_evaluation_only() -> None:
    """All params fixed → no optimisation, value uses the fixed params."""
    strikes, vols = _synthetic_slice()
    fit = NoArbSabrInterpolation(
        strikes, vols, _TAU, _FWD,
        alpha=_ALPHA, beta=_BETA, nu=_NU, rho=_RHO,
        alpha_is_fixed=True, beta_is_fixed=True,
        nu_is_fixed=True, rho_is_fixed=True,
    )
    assert fit.converged()
    tolerance.exact(fit.alpha(), _ALPHA)
    tolerance.exact(fit.beta(), _BETA)
    tolerance.exact(fit.nu(), _NU)
    tolerance.exact(fit.rho(), _RHO)
    # Residuals are ~0 because the fixed params generated the slice.
    assert fit.rms_error() < 1e-12


def test_callable_evaluation_matches_free_function() -> None:
    strikes, vols = _synthetic_slice()
    fit = NoArbSabrInterpolation(
        strikes, vols, _TAU, _FWD,
        alpha=_ALPHA, beta=_BETA, nu=_NU, rho=_RHO,
        alpha_is_fixed=True, beta_is_fixed=True,
        nu_is_fixed=True, rho_is_fixed=True,
    )
    expected = no_arb_sabr_volatility(0.06, _FWD, _TAU, _ALPHA, _BETA, _NU, _RHO)
    tolerance.tight(fit(0.06), expected)
