"""The functions that C++ QuantLib takes from Boost: gamma, non-central chi-squared and Student's t.

Reference: migration-harness/references/java/math/distributions/boost/special/functions.json
Probe:     migration-harness/cpp/probes/java/math/distributions/boost_special_functions_probe.cpp
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.distributions import boost_gamma
from pquantlib.math.distributions.boost_non_central_chi_squared import BoostNonCentralChiSquared
from pquantlib.math.distributions.boost_student_t import BoostStudentT
from pquantlib.testing import reference_reader

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/math/distributions/boost/special/functions")["cases"]
}

type _Function = Callable[[float], float]


def _functions(inputs: dict[str, Any]) -> tuple[dict[str, tuple[str, _Function]], _Function]:
    """The functions of a case by the name of their results, with their argument, and the density."""
    match inputs["kind"]:
        case "gamma":
            a = inputs["a"]
            return {
                "p": ("x", lambda x: boost_gamma.gamma_p(a, x)),
                "q": ("x", lambda x: boost_gamma.gamma_q(a, x)),
                "derivative": ("x", lambda x: boost_gamma.gamma_p_derivative(a, x)),
                "p_inverse": ("u", lambda u: boost_gamma.gamma_p_inv(a, u)),
                "q_inverse": ("u", lambda u: boost_gamma.gamma_q_inv(a, u)),
            }, lambda x: boost_gamma.gamma_p_derivative(a, x)
        case "chi2":
            d = BoostNonCentralChiSquared(inputs["df"], inputs["ncp"])
            return {
                "cdf": ("x", d.cdf),
                "complement": ("x", d.complement),
                "pdf": ("x", d.pdf),
                "quantile": ("u", d.quantile),
            }, d.pdf
        case _:
            t = BoostStudentT(inputs["df"])
            return {"cdf": ("x", t.cdf), "pdf": ("x", t.pdf), "quantile": ("u", t.quantile)}, t.pdf


@pytest.mark.parametrize("name", list(_CASES))
def test_matches_boost(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    functions, density = _functions(inputs)
    assert set(expected) - {"lgamma"} == set(functions)
    different: list[str] = []

    def compare(what: str, x: float, actual: float, e: float, noise: float) -> None:
        if not __import__('tolspy3').under((actual), (e), (max(1.0e-12 * abs(e), noise)), False, 'pquantlib/tests/math/distributions/test_boost_special_functions.py:61'):
            different.append(f"{what} at {x}: {actual}, C++ {e}")

    if "lgamma" in expected:
        compare("lgamma", inputs["a"], boost_gamma.lgamma(inputs["a"]), expected["lgamma"], 0.0)
    for what, (argument, f) in functions.items():
        assert len(expected[what]) == len(inputs[argument]) > 0
        for x, e in zip(inputs[argument], expected[what], strict=True):
            # Close to one a probability has few digits for its tail: when it changes in its last bit, C++'s own
            # chi-squared quantiles move by 1 to 4 times ulp(p) / density, up to 1.2e-9 of their value for 1 - 1e-8.
            # Values below 1e-300 are close to the smallest double and have lost their digits.
            noise = math.ulp(x) / density(e) if what == "quantile" and x > 0.5 else 1.0e-300
            compare(what, x, f(x), e, noise)
    assert not different, "\n".join(different)


def test_arguments_must_be_in_range() -> None:
    calls: list[Callable[[], object]] = [
        lambda: boost_gamma.gamma_p(0.0, 1.0),
        lambda: boost_gamma.gamma_q(1.0, -1.0),
        lambda: boost_gamma.gamma_p_inv(1.0, 1.5),
        lambda: BoostNonCentralChiSquared(0.0, 1.0),
        lambda: BoostNonCentralChiSquared(1.0, -1.0),
        lambda: BoostStudentT(0.0),
    ]
    for call in calls:
        with pytest.raises(LibraryException):
            call()
