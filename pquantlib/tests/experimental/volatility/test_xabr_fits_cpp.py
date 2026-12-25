"""Calibrations of the SVI and no-arbitrage SABR interpolations against C++.

The slices do not lie on the models, so the restarts, the accepted error, the
choice between weighted and largest error and the reason to stop all show.

Probe source: migration-harness/cpp/probes/v143_experimental_xabrfit/probe.cpp
Reference:    migration-harness/references/v143/experimental/xabrfit.json
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.experimental.volatility.no_arb_sabr_interpolated_smile_section import (
    NoArbSabrInterpolatedSmileSection,
)
from pquantlib.experimental.volatility.no_arb_sabr_interpolation import NoArbSabrInterpolation
from pquantlib.experimental.volatility.svi_interpolated_smile_section import (
    SviInterpolatedSmileSection,
)
from pquantlib.experimental.volatility.svi_interpolation import SviInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date

_REF: dict[str, Any] = reference_reader.load("v143/experimental/xabrfit")
_CASES: list[dict[str, Any]] = _REF["cases"]
_FITS = [c for c in _CASES if not c["kind"].endswith("section")]
_SECTIONS = [c for c in _CASES if c["kind"].endswith("section")]


def _id(case: dict[str, Any]) -> str:
    return f"{case['kind']}: {case['name']}"


def _all_tight(actual: Sequence[float], expected: Sequence[float], reason: str) -> None:
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        tolerance.tight(a, e, reason=f"{reason}[{i}]")


def _fit(case: dict[str, Any]) -> SviInterpolation | NoArbSabrInterpolation:
    end_criteria = EndCriteria(3, 2, 1e-8, 1e-8, 1e-8) if case["method"] == "short" else None
    method = Simplex(0.01) if case["method"] == "simplex" else None
    cls = SviInterpolation if case["kind"] == "svi" else NoArbSabrInterpolation
    fit = cls(
        case["strikes"], case["vols"], case["t"], case["forward"], *case["start"], *case["fixed"],
        vega_weighted=case["vega_weighted"],
        end_criteria=end_criteria,
        optimization_method=method,
        error_accept=case["error_accept"],
        use_max_error=case["use_max_error"],
        max_guesses=case["max_guesses"],
    )
    if case["update_twice"]:
        fit.update()
    return fit


@pytest.mark.parametrize("case", [c for c in _FITS if "error" not in c], ids=_id)
def test_fit_matches_cpp(case: dict[str, Any]) -> None:
    fit = _fit(case)
    if isinstance(fit, SviInterpolation):
        params = [fit.a(), fit.b(), fit.sigma(), fit.rho(), fit.m()]
    else:
        params = [fit.alpha(), fit.beta(), fit.nu(), fit.rho()]
    _all_tight(params, case["params"], "params")
    tolerance.tight(fit.rms_error(), case["rms_error"], reason="rms_error")
    tolerance.tight(fit.max_error(), case["max_error"], reason="max_error")
    assert fit.end_criteria() == case["end_criteria"]
    strikes = case["strikes"]
    curve = [fit(k) for k in strikes]
    curve += [fit.value(0.8 * strikes[0]), fit.value(1.2 * strikes[-1])]
    _all_tight(curve, case["curve"], "curve")


@pytest.mark.parametrize("case", [c for c in _FITS if "error" in c], ids=_id)
def test_fit_refuses_what_cpp_refuses(case: dict[str, Any]) -> None:
    with pytest.raises(LibraryException) as caught:
        _fit(case)
    # C++ prints the numbers of its messages without a trailing ".0", and on Linux the sign of a NaN
    assert str(caught.value).replace(".0)", ")").replace(".0,", ",").replace(
        "0.0 not", "0 not"
    ) == case["error"].replace("-nan", "nan")


def test_fit_is_read_inside_its_strikes_only() -> None:
    fit = _fit(_FITS[0])
    with pytest.raises(LibraryException, match=r"extrapolation at 0\.2 not allowed"):
        fit(0.2)
    for call in (fit.primitive, fit.derivative, fit.second_derivative):
        with pytest.raises(LibraryException, match=r"XABR .* not implemented"):
            call(0.03)


@pytest.mark.parametrize("case", _SECTIONS, ids=_id)
def test_interpolated_section_matches_cpp(case: dict[str, Any]) -> None:
    today = Date(_REF["today"])
    ObservableSettings().evaluation_date = today
    market: dict[str, Any] = {
        "option_date": Date(case["expiry"]),
        "forward": case["forward"],
        "strikes": case["strikes"],
        "vols": case["vols"],
        "atm_volatility": case["atm"],
        "has_floating_strikes": case["floating"],
        "vega_weighted": case["vega_weighted"],
    }
    section = (
        SviInterpolatedSmileSection(**market)
        if case["kind"] == "svi_section"
        else NoArbSabrInterpolatedSmileSection(
            **market,
            alpha=0.028, beta=0.55, nu=0.30, rho=-0.10,
            alpha_is_fixed=True, beta_is_fixed=True, nu_is_fixed=True, rho_is_fixed=True,
        )
    )
    tolerance.tight(section.min_strike(), case["min_strike"], reason="min_strike")
    tolerance.tight(section.max_strike(), case["max_strike"], reason="max_strike")
    tolerance.tight(section.atm_level(), case["atm_level"], reason="atm_level")
    tolerance.tight(section.rms_error(), case["rms_error"], reason="rms_error")
    tolerance.tight(section.max_error(), case["max_error"], reason="max_error")
    assert section.end_criteria() == case["end_criteria"]
    strikes = [0.005, 0.01, 0.022, 0.03, 0.041, 0.08]
    _all_tight([section.volatility(k) for k in strikes], case["volatility"], "volatility")
    _all_tight([section.variance(k) for k in strikes], case["variance"], "variance")
