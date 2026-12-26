"""Cross-validate the Student-t family against C++ v1.44.1.

Reference: ``migration-harness/references/v143/math/distributions.json`` —
``student`` and ``inverse_student``. Degrees of freedom run from 1 (Cauchy,
where the tails are heaviest and the CDF hardest to invert) to 200 (nearly
normal), and ``x`` reaches +/-50 so the heavy tail is pinned, not just the body.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.distributions.student_t_distribution import (
    CumulativeStudentDistribution,
    InverseCumulativeStudent,
    StudentDistribution,
)
from pquantlib.testing import tolerance


def test_pdf_matches_cpp_tight(v143: dict[str, Any]) -> None:
    for block in v143["student"]:
        pdf = StudentDistribution(block["n"])
        for x, expected in block["pdf"]:
            tolerance.tight(pdf(x), expected, reason=f"n={block['n']}, x={x}")


def test_cdf_matches_cpp_tight(v143: dict[str, Any]) -> None:
    for block in v143["student"]:
        cdf = CumulativeStudentDistribution(block["n"])
        for x, expected in block["cdf"]:
            tolerance.tight(cdf(x), expected, reason=f"n={block['n']}, x={x}")


def test_inverse_matches_cpp_tight(v143: dict[str, Any]) -> None:
    for case in v143["inverse_student"]["cases"]:
        tolerance.tight(InverseCumulativeStudent(case["n"])(case["y"]), case["v"], reason=f"n={case['n']}, y={case['y']}")


def test_inverse_actually_inverts_the_cdf(v143: dict[str, Any]) -> None:
    """Independent check that the pinned roots are roots."""
    for case in v143["inverse_student"]["cases"]:
        cdf = CumulativeStudentDistribution(case["n"])
        tolerance.custom(
            cdf(case["v"]),
            case["y"],
            abs_tol=2e-13,
            rel_tol=0.0,
            reason="the logarithms of gamma in the CDF have an error of 1.2e-13 for n = 200, in C++ as well",
        )


def test_non_positive_degrees_of_freedom_raise() -> None:
    with pytest.raises(LibraryException, match="invalid parameter for t-distribution"):
        StudentDistribution(0)
    with pytest.raises(LibraryException, match="invalid parameter for t-distribution"):
        CumulativeStudentDistribution(-1)


def test_inverse_rejects_arguments_outside_the_unit_interval() -> None:
    inv = InverseCumulativeStudent(5)
    with pytest.raises(LibraryException, match="undefined: must be 0 < x < 1"):
        inv(-0.1)
    with pytest.raises(LibraryException, match="undefined: must be 0 < x < 1"):
        inv(1.1)
