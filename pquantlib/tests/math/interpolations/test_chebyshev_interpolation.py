"""Cross-validate ChebyshevInterpolation against the L10-C C++ probe.

Reference: ``migration-harness/references/cluster/l10c.json`` —
``chebyshev_interpolation`` section. n=10 nodes, SecondKind, function
sin remapped to ``[0, pi]``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math import elementwise
from pquantlib.math.interpolations.chebyshev_interpolation import (
    ChebyshevInterpolation,
    PointsType,
    chebyshev_nodes_canonical,
)
from pquantlib.testing import reference_reader, tolerance


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("cluster/l10c")


def test_canonical_nodes_first_kind() -> None:
    """FirstKind nodes match C++ ``-cos((i+0.5)*pi/n)``."""
    nodes = chebyshev_nodes_canonical(10, PointsType.FirstKind)
    for i in range(10):
        tolerance.tight(float(nodes[i]), -math.cos((i + 0.5) * math.pi / 10))


def test_canonical_nodes_second_kind_match_cpp(cpp: dict[str, Any]) -> None:
    """SecondKind nodes match the C++ probe's canonical nodes."""
    block = cpp["chebyshev_interpolation"]
    expected = [float(e) for e in block["nodes_canonical"]]
    nodes = chebyshev_nodes_canonical(10, PointsType.SecondKind)
    for i in range(10):
        tolerance.tight(float(nodes[i]), expected[i])


def _sine(t: float) -> float:
    """The sine from 0 to pi, as a function of a number from -1 to 1."""
    return math.sin(0.5 * math.pi * (1.0 + t))


def test_pillar_values_match_cpp(cpp: dict[str, Any]) -> None:
    block = cpp["chebyshev_interpolation"]
    interp = ChebyshevInterpolation(n=10, f=_sine, points_type=PointsType.SecondKind)
    for node, expected in zip(interp.nodes(), block["pillar_values"], strict=True):
        tolerance.tight(interp(float(node)), float(expected))


def test_intermediates_match_cpp(cpp: dict[str, Any]) -> None:
    block = cpp["chebyshev_interpolation"]
    interp = ChebyshevInterpolation(n=10, f=_sine, points_type=PointsType.SecondKind)
    for t, expected in zip(block["mids_canonical"], block["interp_at_mids"], strict=True):
        tolerance.tight(interp(float(t)), float(expected))


def test_close_to_sin_approximation_error(cpp: dict[str, Any]) -> None:
    """Approximation error vs true ``sin`` is bounded.

    With n=10 SecondKind nodes on ``[0, pi]`` the Chebyshev polynomial
    approximation of ``sin`` has roughly 1e-7 error at off-pillar
    points. This is the *approximation* error (the gap between the
    interpolating polynomial and the true function), not the
    implementation error (the gap between Python and C++ interpolants
    of the same data — that one is TIGHT).
    """
    block = cpp["chebyshev_interpolation"]
    mids = [float(e) for e in block["mids_canonical"]]
    expected_sin = [float(e) for e in block["sin_at_remapped_mids"]]
    interp = ChebyshevInterpolation(
        n=10, f=_sine, points_type=PointsType.SecondKind
    )
    for x, y in zip(mids, expected_sin, strict=True):
        tolerance.custom(
            interp(x), y,
            abs_tol=1.0e-6, rel_tol=1.0e-6,
            reason=(
                "n=10 Chebyshev polynomial approximation error to sin "
                "on [0, pi] is ~1e-7 at off-pillar samples"
            ),
        )


def test_values_argument_constructor() -> None:
    """Pass explicit y-values instead of a callable ``f``."""
    nodes = chebyshev_nodes_canonical(5, PointsType.SecondKind)
    ys = elementwise.sin(nodes)  # sin(t) for t in [-1, 1]
    interp = ChebyshevInterpolation(values=ys, points_type=PointsType.SecondKind)
    for i, t in enumerate(nodes):
        tolerance.tight(interp(float(t)), float(ys[i]))


def test_update_y_replaces_values() -> None:
    interp = ChebyshevInterpolation(n=5, f=lambda x: x)
    # Identity function: value at node t is t.
    nodes = interp.nodes()
    for t in nodes:
        tolerance.tight(interp(float(t)), float(t))
    # Replace y-values with all-1s.
    interp.update_y(np.ones(5))
    for t in nodes:
        tolerance.tight(interp(float(t)), 1.0)


def test_first_kind_nodes_exclude_endpoints() -> None:
    """FirstKind nodes lie strictly inside ``(-1, 1)``."""
    nodes = chebyshev_nodes_canonical(7, PointsType.FirstKind)
    assert float(nodes[0]) > -1.0
    assert float(nodes[-1]) < 1.0


def test_second_kind_nodes_include_endpoints() -> None:
    """SecondKind nodes include ``-1`` and ``+1``."""
    nodes = chebyshev_nodes_canonical(7, PointsType.SecondKind)
    tolerance.tight(float(nodes[0]), -1.0)
    tolerance.tight(float(nodes[-1]), 1.0)


def test_update_y_length_mismatch_raises() -> None:
    interp = ChebyshevInterpolation(n=5, f=math.sin)
    with pytest.raises(LibraryException):
        interp.update_y(np.array([1.0, 2.0]))  # wrong length


def test_n_below_2_raises() -> None:
    with pytest.raises(LibraryException):
        ChebyshevInterpolation(n=1, f=math.sin)
