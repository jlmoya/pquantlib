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


def _functions(inputs: dict[str, Any]) -> dict[str, tuple[str, _Function]]:
    """The functions of a case by the name of their results, with their argument."""
    match inputs["kind"]:
        case "gamma":
            a = inputs["a"]
            return {
                "p": ("x", lambda x: boost_gamma.gamma_p(a, x)),
                "q": ("x", lambda x: boost_gamma.gamma_q(a, x)),
                "derivative": ("x", lambda x: boost_gamma.gamma_p_derivative(a, x)),
                "p_inverse": ("u", lambda u: boost_gamma.gamma_p_inv(a, u)),
                "q_inverse": ("u", lambda u: boost_gamma.gamma_q_inv(a, u)),
            }
        case "chi2":
            d = BoostNonCentralChiSquared(inputs["df"], inputs["ncp"])
            return {
                "cdf": ("x", d.cdf),
                "complement": ("x", d.complement),
                "pdf": ("x", d.pdf),
                "quantile": ("u", d.quantile),
            }
        case _:
            t = BoostStudentT(inputs["df"])
            return {"cdf": ("x", t.cdf), "pdf": ("x", t.pdf), "quantile": ("u", t.quantile)}


@pytest.mark.parametrize("name", list(_CASES))
def test_matches_boost(name: str) -> None:
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    functions = _functions(inputs)
    assert set(expected) - {"lgamma"} == set(functions)
    different: list[str] = []

    def compare(what: str, x: float, actual: float, e: float) -> None:
        # values below 1e-300 are close to the smallest double and have lost their digits
        if not abs(actual - e) <= max(1.0e-12 * abs(e), 1.0e-300):
            different.append(f"{what} at {x}: {actual}, C++ {e}")

    if "lgamma" in expected:
        compare("lgamma", inputs["a"], boost_gamma.lgamma(inputs["a"]), expected["lgamma"])
    for what, (argument, f) in functions.items():
        assert len(expected[what]) == len(inputs[argument]) > 0
        for x, e in zip(inputs[argument], expected[what], strict=True):
            compare(what, x, f(x), e)
    assert not different, "\n".join(different)


def test_non_centrality_upper_limit_is_inclusive() -> None:
    # Boost's default root iteration allowance rounds away at this double.
    limit = 2.0**63
    BoostNonCentralChiSquared(1.0, math.nextafter(limit, 0.0))
    BoostNonCentralChiSquared(1.0, limit)


@pytest.mark.parametrize(
    ("ncp", "value"),
    [(math.nextafter(2.0**63, math.inf), "9.2233720368547779e+18"), (1e20, "1e+20")],
)
def test_rejects_finite_non_centrality_above_limit(ncp: float, value: str) -> None:
    with pytest.raises(LibraryException) as error:
        BoostNonCentralChiSquared(1.0, ncp)
    assert str(error.value) == (
        "Error in function boost::math::non_central_chi_squared_distribution<double>::"
        "non_central_chi_squared_distribution(double,double): "
        f"Non centrality parameter is {value}, but must be > 0, and a countable value such that x+1 != x"
    )


@pytest.mark.parametrize(
    ("ncp", "value"),
    [(-1.0, "-1"), (-0.1, "-0.10000000000000001"), (-math.inf, "-inf"), (math.inf, "inf"), (math.nan, "nan")],
)
def test_rejects_negative_or_nonfinite_non_centrality(ncp: float, value: str) -> None:
    with pytest.raises(LibraryException) as error:
        BoostNonCentralChiSquared(1.0, ncp)
    assert str(error.value) == (
        "Error in function boost::math::non_central_chi_squared_distribution<double>::"
        "non_central_chi_squared_distribution(double,double): "
        f"Non centrality parameter is {value}, but must be > 0, and a countable value such that x+1 != x"
    )


@pytest.mark.parametrize(
    ("df", "ncp", "value"),
    [
        (0.0, -1.0, "0"),
        (-0.0, 1.0, "-0"),
        (-0.1, 1.0, "-0.10000000000000001"),
        (-math.inf, 1.0, "-inf"),
        (math.inf, math.inf, "inf"),
        (math.nan, 1.0, "nan"),
    ],
)
def test_non_central_chi_squared_checks_degrees_of_freedom_first(df: float, ncp: float, value: str) -> None:
    with pytest.raises(LibraryException) as error:
        BoostNonCentralChiSquared(df, ncp)
    assert str(error.value) == (
        "Error in function boost::math::non_central_chi_squared_distribution<double>::"
        "non_central_chi_squared_distribution(double,double): "
        f"Degrees of freedom argument is {value}, but must be > 0 !"
    )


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
