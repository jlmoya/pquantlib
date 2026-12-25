"""Laplace interpolation on grids of one to three dimensions.

Probe source: migration-harness/cpp/probes/v143_experimental_laplace/probe.cpp
Reference:    migration-harness/references/v143/experimental/laplace.json
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.experimental.math.laplace_interpolation import (
    LaplaceInterpolation,
    laplace_interpolation,
)
from pquantlib.math.matrix import matrix_product
from pquantlib.math.matrixutilities.bicgstab import BiCGstab
from pquantlib.testing import reference_reader, tolerance

_REF: dict[str, Any] = reference_reader.load("v143/experimental/laplace")


def _nan(values: Sequence[float | None]) -> list[float]:
    return [math.nan if v is None else v for v in values]


@pytest.mark.parametrize("case", _REF["grids"], ids=lambda c: c["name"])
def test_grids(case: dict[str, Any]) -> None:
    x: list[list[float]] = case["x"]
    coordinates = list(itertools.product(*(range(len(xi)) for xi in x)))
    values = dict(zip(coordinates, _nan(case["values"]), strict=True))

    def build() -> LaplaceInterpolation:
        return LaplaceInterpolation(
            lambda c: values[tuple(c)], x, case["rel_tol"], case["max_iter_multiplier"]
        )

    if "error" in case:
        with pytest.raises(LibraryException, match=case["error"]):
            build()
        return
    f = build()
    for c, expected in zip(coordinates, case["result"], strict=True):
        tolerance.tight(f(c), expected, reason=f"at {c}")


@pytest.mark.parametrize("case", _REF["matrices"], ids=lambda c: c["name"])
def test_matrices(case: dict[str, Any]) -> None:
    m = np.array([_nan(row) for row in case["matrix"]])
    laplace_interpolation(m, case["x"], case["y"])
    result: list[list[float]] = case["result"]
    assert m.shape == (len(result), len(result[0]))
    for i, row in enumerate(result):
        for j, expected in enumerate(row):
            tolerance.tight(float(m[i, j]), expected, reason=f"at ({i}, {j})")


@pytest.mark.parametrize("case", _REF["solver"])
def test_solver(case: dict[str, Any]) -> None:
    a = np.array(case["a"])
    solver = BiCGstab(lambda x: matrix_product(a, x), 50, 1.0e-10)
    if "error" in case:
        with pytest.raises(LibraryException, match=case["error"]):
            solver.solve(np.array(case["b"]))
        return
    for actual, expected in zip(solver.solve(np.array(case["b"])).x, case["x"], strict=True):
        tolerance.tight(float(actual), expected)


def test_number_of_coordinates() -> None:
    f = LaplaceInterpolation(lambda _: 1.0, [[0.0, 1.0], [0.0, 1.0]])
    message = r"LaplaceInterpolation::operator\(\): expected 2 coordinates, got 1"
    with pytest.raises(LibraryException, match=message):
        f([0])
