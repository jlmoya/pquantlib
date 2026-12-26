"""Cross-validate the chi-square family against the v1.43 C++ probe.

Reference: ``migration-harness/references/v143/math/distributions.json`` —
``cumulative_chi_square``, ``noncentral_chi_square`` and
``inverse_noncentral_chi_square``.

The non-central block is also the regression test for the divergence this
cluster fixed: the port used to delegate to ``scipy.stats.ncx2.cdf``, which
disagrees with C++ by a factor of twelve at ``df=30, ncp=100, x=3`` because
the C++ series stops on a 1e-12 *absolute* bound. Sampling into the far tail
is therefore not decoration — it is the whole point.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.distributions.chi_square_distribution import (
    CumulativeChiSquareDistribution,
    InverseNonCentralCumulativeChiSquareDistribution,
    NonCentralCumulativeChiSquareSankaranApprox,
)
from pquantlib.math.distributions.non_central_chi_square_distribution import (
    NonCentralCumulativeChiSquareDistribution,
)
from pquantlib.testing import tolerance


def test_central_cdf_matches_cpp_tight(v143: dict[str, Any]) -> None:
    for case in v143["cumulative_chi_square"]:
        tolerance.tight(
            CumulativeChiSquareDistribution(case["df"])(case["x"]),
            case["v"],
            reason=f"df={case['df']}, x={case['x']}",
        )


def test_non_central_cdf_matches_cpp_tight(v143: dict[str, Any]) -> None:
    for case in v143["noncentral_chi_square"]:
        tolerance.tight(
            NonCentralCumulativeChiSquareDistribution(case["df"], case["ncp"])(case["x"]),
            case["cdf"],
            reason=f"df={case['df']}, ncp={case['ncp']}, x={case['x']}",
        )


def test_non_central_cdf_reproduces_the_series_truncation_in_the_far_tail(
    v143: dict[str, Any],
) -> None:
    """The deep-tail values are the ones scipy could not reproduce.

    Asserted separately so a future re-delegation to ``scipy.stats.ncx2``
    fails here loudly rather than drifting past a body-only test.
    """
    deep = [c for c in v143["noncentral_chi_square"] if 0.0 < c["cdf"] < 1e-20]
    assert deep, "probe no longer covers the far tail"
    for case in deep:
        tolerance.tight(
            NonCentralCumulativeChiSquareDistribution(case["df"], case["ncp"])(case["x"]),
            case["cdf"],
            reason=f"df={case['df']}, ncp={case['ncp']}, x={case['x']}",
        )


def test_sankaran_matches_cpp_tight(v143: dict[str, Any]) -> None:
    for case in v143["noncentral_chi_square"]:
        if case["sankaran"] is None:
            continue
        tolerance.tight(
            NonCentralCumulativeChiSquareSankaranApprox(case["df"], case["ncp"])(case["x"]),
            case["sankaran"],
            reason=f"df={case['df']}, ncp={case['ncp']}, x={case['x']}",
        )


def test_inverse_non_central_matches_cpp_tight(v143: dict[str, Any]) -> None:
    block = v143["inverse_noncentral_chi_square"]
    for case in block["cases"]:
        if case["v"] == "raises":
            continue
        inv = InverseNonCentralCumulativeChiSquareDistribution(
            case["df"], case["ncp"], block["max_evaluations"], block["accuracy"]
        )
        tolerance.tight(
            inv(case["x"]),
            case["v"],
            reason=f"df={case['df']}, ncp={case['ncp']}, x={case['x']}",
        )


def test_inverse_non_central_exhausts_its_budget_where_cpp_does(v143: dict[str, Any]) -> None:
    """The raise is pinned behaviour: the bracket search and Brent share 10 evaluations."""
    block = v143["inverse_noncentral_chi_square"]
    raising = [c for c in block["cases"] if c["v"] == "raises"]
    assert len(raising) == 25, "probe no longer covers the budget-exhaustion cases"
    for case in raising:
        inv = InverseNonCentralCumulativeChiSquareDistribution(
            case["df"], case["ncp"], block["max_evaluations"], block["accuracy"]
        )
        with pytest.raises(LibraryException, match="maximum number of function evaluations"):
            inv(case["x"])


def test_sankaran_with_underflowing_squared_degrees_of_freedom() -> None:
    cdf = NonCentralCumulativeChiSquareSankaranApprox(1e-200, 0.0)
    assert math.isnan(cdf(1.0))
