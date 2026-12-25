"""SABR and ZABR calibrations against C++, on slices that the models cannot match exactly."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.sabr_interpolation import SABR, SABRInterpolation
from pquantlib.math.interpolations.zabr_formula import ZabrEvaluation
from pquantlib.math.interpolations.zabr_interpolation import Zabr, ZabrInterpolation
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight

_CASES: list[dict[str, Any]] = load("v143/math/sabrfit")["cases"]
_EVALUATIONS = {
    "zabr": ZabrEvaluation.ShortMaturityLognormal,
    "zabr_normal": ZabrEvaluation.ShortMaturityNormal,
    "zabr_local": ZabrEvaluation.LocalVolatility,
}


def _id(case: dict[str, Any]) -> str:
    return f"{case['kind']}: {case['name']}"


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
    slice_ = (case["strikes"], case["vols"], case["t"], case["forward"], *case["start"], *case["fixed"])
    if case["kind"] == "sabr":
        volatility_type = VolatilityType.Normal if case["normal"] else VolatilityType.ShiftedLognormal
        fit = SABRInterpolation(*slice_, **_settings(case), volatility_type=volatility_type)
    else:
        fit = ZabrInterpolation(*slice_, **_settings(case))
    if case["update_twice"]:
        fit.update()
    return fit


def _check(fit: SABRInterpolation | ZabrInterpolation, case: dict[str, Any], subtests: pytest.Subtests) -> None:
    params: list[Callable[[], float]] = [fit.alpha, fit.beta, fit.nu, fit.rho]
    if isinstance(fit, ZabrInterpolation):
        params.append(fit.gamma)
    strikes = case["strikes"]
    curve = [fit(k) for k in strikes] + [fit.value(0.8 * strikes[0]), fit.value(1.2 * strikes[-1])]
    results = {
        "params": ([p() for p in params], case["params"]),
        "errors": ([fit.rms_error(), fit.max_error()], [case["rms_error"], case["max_error"]]),
        "weights": (fit.interpolation_weights().tolist(), case["weights"]),
        "curve": (curve, case["curve"]),
    }
    for name, (actual, expected) in results.items():
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            with subtests.test(f"{name}[{i}]"):
                tight(a, e)
    assert fit.end_criteria() == case["end_criteria"]


@pytest.mark.parametrize("case", [c for c in _CASES if "error" not in c], ids=_id)
def test_fit_matches_cpp(case: dict[str, Any], subtests: pytest.Subtests) -> None:
    _check(_fit(case), case, subtests)


@pytest.mark.parametrize("case", [c for c in _CASES if "error" in c], ids=_id)
def test_fit_refuses_what_cpp_refuses(case: dict[str, Any]) -> None:
    with pytest.raises(LibraryException) as caught:
        _fit(case)
    # C++ prints the numbers of its messages without a trailing ".0"
    assert str(caught.value).replace("-1.0 ", "-1 ").replace("0.0 not", "0 not").replace(
        "shift 0.0", "shift 0"
    ) == case["error"]


def test_factories_pass_their_settings_on(subtests: pytest.Subtests) -> None:
    for kind, name in (("sabr", "simplex"), ("zabr", "simplex"), ("zabr", "largest error")):
        case = next(c for c in _CASES if c["kind"] == kind and c["name"] == name)
        factory = SABR if kind == "sabr" else Zabr
        smile = factory(case["t"], case["forward"], *case["start"], *case["fixed"], **_settings(case))
        _check(smile.interpolate(case["strikes"], case["vols"]), case, subtests)
