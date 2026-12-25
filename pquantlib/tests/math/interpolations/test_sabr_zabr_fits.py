"""Calibrations of the SABR and ZABR interpolations against C++.

The slices do not lie on the models, so the restarts, the accepted error, the
choice between weighted and largest error and the reason to stop all show.

Probe source: migration-harness/cpp/probes/v143_math_xabrfit/probe.cpp
Reference:    migration-harness/references/v143/math/xabrfit.json
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.sabr_interpolation import SABR, SABRInterpolation
from pquantlib.math.interpolations.zabr_formula import ZabrEvaluation
from pquantlib.math.interpolations.zabr_interpolation import Zabr, ZabrInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.sabr_interpolated_smile_section import (
    SabrInterpolatedSmileSection,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.volatility.zabr_interpolated_smile_section import (
    ZabrInterpolatedSmileSection,
)
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date

_REF: dict[str, Any] = reference_reader.load("v143/math/xabrfit")
_CASES: list[dict[str, Any]] = _REF["cases"]
_FITS = [c for c in _CASES if not c["kind"].endswith("section")]
_SECTIONS = [c for c in _CASES if c["kind"].endswith("section")]
_EVALUATIONS = {
    "zabr_lognormal": ZabrEvaluation.ShortMaturityLognormal,
    "zabr_normal": ZabrEvaluation.ShortMaturityNormal,
    "zabr_local": ZabrEvaluation.LocalVolatility,
}


def _id(case: dict[str, Any]) -> str:
    return f"{case['kind']}: {case['name']}"


def _all_tight(actual: Sequence[float], expected: Sequence[float], reason: str) -> None:
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        tolerance.tight(a, e, reason=f"{reason}[{i}]")


def _settings(case: dict[str, Any]) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "vega_weighted": case["vega_weighted"],
        "end_criteria": EndCriteria(3, 2, 1e-8, 1e-8, 1e-8) if case["method"] == "short" else None,
        "optimization_method": Simplex(0.01) if case["method"] == "simplex" else None,
        "error_accept": case["error_accept"],
        "use_max_error": case["use_max_error"],
        "max_guesses": case["max_guesses"],
    }
    if case["kind"] == "sabr":
        settings["shift"] = case["shift"]
    else:
        settings["evaluation"] = _EVALUATIONS[case["kind"]]
    return settings


def _fit(case: dict[str, Any]) -> SABRInterpolation | ZabrInterpolation:
    slice_ = (case["strikes"], case["vols"], case["t"], case["forward"])
    fit = (
        SABRInterpolation(
            *slice_, *case["start"], *case["fixed"], **_settings(case),
            volatility_type=(
                VolatilityType.Normal if case["normal"] else VolatilityType.ShiftedLognormal
            ),
        )
        if case["kind"] == "sabr"
        else ZabrInterpolation(*slice_, *case["start"], *case["fixed"], **_settings(case))
    )
    if case["update_twice"]:
        fit.update()
    return fit


def _params(
    fit: SABRInterpolation | ZabrInterpolation
    | SabrInterpolatedSmileSection | ZabrInterpolatedSmileSection,
) -> list[float]:
    params = [fit.alpha(), fit.beta(), fit.nu(), fit.rho()]
    if isinstance(fit, (ZabrInterpolation, ZabrInterpolatedSmileSection)):
        params.append(fit.gamma())
    return params


@pytest.mark.parametrize("case", [c for c in _FITS if "error" not in c], ids=_id)
def test_fit_matches_cpp(case: dict[str, Any]) -> None:
    fit = _fit(case)
    _all_tight(_params(fit), case["params"], "params")
    tolerance.tight(fit.rms_error(), case["rms_error"], reason="rms_error")
    tolerance.tight(fit.max_error(), case["max_error"], reason="max_error")
    assert fit.end_criteria() == case["end_criteria"]
    _all_tight(fit.interpolation_weights().tolist(), case["weights"], "weights")
    strikes = case["strikes"]
    curve = [fit(k) for k in strikes]
    curve += [fit.value(0.8 * strikes[0]), fit.value(1.2 * strikes[-1])]
    _all_tight(curve, case["curve"], "curve")


def _numbers(message: str) -> str:
    """The message with every number in one form: C++ prints ``-1``, Python ``-1.0``."""
    return re.sub(r"-?\d+(\.\d+)?", lambda m: f"{float(m.group()):g}", message)


@pytest.mark.parametrize("case", [c for c in _FITS if "error" in c], ids=_id)
def test_fit_refuses_what_cpp_refuses(case: dict[str, Any]) -> None:
    with pytest.raises(LibraryException) as caught:
        _fit(case)
    assert _numbers(str(caught.value)) == _numbers(case["error"])


@pytest.mark.parametrize("name", ["one start", "vega, one start", "largest error", "simplex"])
@pytest.mark.parametrize("kind", ["sabr", "zabr_lognormal"])
def test_factory_passes_its_settings_on(kind: str, name: str) -> None:
    case = next(c for c in _FITS if c["kind"] == kind and c["name"] == name)
    factory_class = SABR if kind == "sabr" else Zabr
    factory = factory_class(
        case["t"], case["forward"], *case["start"], *case["fixed"], **_settings(case)
    )
    assert factory.global_
    fit = factory.interpolate(case["strikes"], case["vols"])
    _all_tight(_params(fit), case["params"], "params")
    tolerance.tight(fit.rms_error(), case["rms_error"], reason="rms_error")
    assert fit.end_criteria() == case["end_criteria"]


@pytest.mark.parametrize("case", _SECTIONS, ids=_id)
def test_interpolated_section_matches_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = Date(_REF["today"])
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
        SabrInterpolatedSmileSection(**market, shift=case["shift"])
        if case["kind"] == "sabr_section"
        else ZabrInterpolatedSmileSection(
            **market, beta=0.5, gamma=1.0, beta_is_fixed=True, gamma_is_fixed=True
        )
    )
    for name in ("min_strike", "max_strike", "atm_level", "rms_error", "max_error"):
        tolerance.tight(getattr(section, name)(), case[name], reason=name)
    assert section.end_criteria() == case["end_criteria"]
    _all_tight(_params(section), case["params"], "params")
    strikes = [0.005, 0.01, 0.022, 0.03, 0.041, 0.08]
    _all_tight([section.volatility(k) for k in strikes], case["volatility"], "volatility")
    _all_tight([section.variance(k) for k in strikes], case["variance"], "variance")
