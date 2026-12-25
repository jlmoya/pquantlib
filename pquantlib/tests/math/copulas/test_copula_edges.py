"""Every copula inside the unit square, on its border and with refused arguments against C++.

Reference: ``migration-harness/cpp/probes/java/math/copulas/copula_edges_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.copulas.ali_mikhail_haq import AliMikhailHaqCopula
from pquantlib.math.copulas.clayton import ClaytonCopula
from pquantlib.math.copulas.farlie_gumbel_morgenstern import FarlieGumbelMorgensternCopula
from pquantlib.math.copulas.frank import FrankCopula
from pquantlib.math.copulas.galambos import GalambosCopula
from pquantlib.math.copulas.gaussian_copula import GaussianCopula
from pquantlib.math.copulas.gumbel import GumbelCopula
from pquantlib.math.copulas.husler_reiss import HuslerReissCopula
from pquantlib.math.copulas.independent import IndependentCopula
from pquantlib.math.copulas.marshall_olkin import MarshallOlkinCopula
from pquantlib.math.copulas.max import MaxCopula
from pquantlib.math.copulas.min import MinCopula
from pquantlib.math.copulas.plackett import PlackettCopula
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load

_CASES: list[dict[str, Any]] = load("java/math/copulas/copula/edges")["cases"]
_COPULAS: dict[str, Callable[..., Callable[[float, float], float]]] = {
    c.__name__: c
    for c in (
        AliMikhailHaqCopula,
        ClaytonCopula,
        FarlieGumbelMorgensternCopula,
        FrankCopula,
        GalambosCopula,
        GaussianCopula,
        GumbelCopula,
        HuslerReissCopula,
        IndependentCopula,
        MarshallOlkinCopula,
        MaxCopula,
        MinCopula,
        PlackettCopula,
    )
}


def _check(call: Callable[[], object], expected: float | str | None) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            call()
        assert str(refused.value) == expected
        return
    actual = call()
    assert isinstance(actual, float)
    if expected is None:
        assert not math.isfinite(actual)
    else:
        tolerance.tight(actual, expected)


@pytest.mark.parametrize("case", _CASES, ids=lambda c: f"{c['name']} {c['inputs']['parameters']}")
def test_matches_cpp(case: dict[str, Any]) -> None:
    make, parameters, expected = _COPULAS[case["name"]], case["inputs"]["parameters"], case["expected"]
    if isinstance(expected, str):
        _check(lambda: make(*parameters), expected)
        return
    copula = make(*parameters)
    xs = case["inputs"]["x"]
    points = [(x, y) for x in xs for y in xs] + [(-0.125, 0.5), (0.5, 1.123456789)]
    for (x, y), value in zip(points, expected, strict=True):
        _check(lambda x=x, y=y: copula(x, y), value)
