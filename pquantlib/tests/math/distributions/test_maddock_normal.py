"""MaddockCumulativeNormal and MaddockInverseCumulativeNormal, which are Boost's normal distribution.

References: migration-harness/references/java/math/distributions/maddock/{cumulative/normal,inverse/normal,normal}.json
Probes:     migration-harness/cpp/probes/java/math/distributions/maddock_*_probe.cpp
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.distributions.cumulative_normal_distribution import MaddockCumulativeNormal
from pquantlib.math.distributions.inverse_cumulative_normal import MaddockInverseCumulativeNormal
from pquantlib.testing import reference_reader

type _Normal = MaddockCumulativeNormal | MaddockInverseCumulativeNormal


def _different(f: _Normal, x: float, expected: float | str) -> str | None:
    """What differs, or nothing. Values below 1e-300 are close to the smallest double and have lost their digits."""
    if expected == "throws":
        with pytest.raises(LibraryException):
            f(x)
        return None
    e = float(expected)
    actual = f(x)
    return None if __import__('tolspy3').under((actual), (e), (max(1.0e-12 * abs(e), 1.0e-300)), False, 'pquantlib/tests/math/distributions/test_maddock_normal.py:29') else f"{f} at {x}: {actual}, C++ {e}"


@pytest.mark.parametrize(
    ("reference", "distribution", "count"),
    [("cumulative/normal", MaddockCumulativeNormal, 481), ("inverse/normal", MaddockInverseCumulativeNormal, 318)],
)
def test_single_points(reference: str, distribution: type[_Normal], count: int) -> None:
    cases: list[dict[str, Any]] = reference_reader.load(f"java/math/distributions/maddock/{reference}")["cases"]
    assert len(cases) == count
    different = [
        _different(distribution(i["average"], i["sigma"]), float(i["x"]), c["expected"])
        for c in cases
        for i in [c["inputs"]]
    ]
    assert not any(different), "\n".join(d for d in different if d)


def test_every_branch_of_boost() -> None:
    cases: list[dict[str, Any]] = reference_reader.load("java/math/distributions/maddock/normal")["cases"]
    assert [c["name"] for c in cases] == ["standard", "shifted"]
    different: list[str | None] = []
    for c in cases:
        i, e = c["inputs"], c["expected"]
        cumulative = MaddockCumulativeNormal(i["average"], i["sigma"])
        inverse = MaddockInverseCumulativeNormal(i["average"], i["sigma"])
        different += [_different(cumulative, x, v) for x, v in zip(i["x"], e["cumulative"], strict=True)]
        different += [_different(inverse, p, v) for p, v in zip(i["p"], e["inverse"], strict=True)]
    assert not any(different), "\n".join(d for d in different if d)


@pytest.mark.parametrize("distribution", [MaddockCumulativeNormal, MaddockInverseCumulativeNormal])
@pytest.mark.parametrize("sigma", [0.0, -1.0])
def test_refuses_a_sigma_that_is_not_positive(distribution: type[_Normal], sigma: float) -> None:
    with pytest.raises(LibraryException, match=r"sigma must be greater than 0\.0"):
        distribution(0.0, sigma)
