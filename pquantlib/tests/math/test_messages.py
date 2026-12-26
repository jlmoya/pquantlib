"""Sums, sizes, interpolations at their nodes, autocovariances, exponentials and factors of matrices.

Reference: migration-harness/references/java/math/messages.json
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.math.array import dot_product, norm2, total
from pquantlib.math.autocovariance import autocorrelations, autocovariances, convolutions, remove_mean
from pquantlib.math.general_linear_least_squares import GeneralLinearLeastSquares
from pquantlib.math.interpolations.chebyshev_interpolation import ChebyshevInterpolation, PointsType
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.kernel_interpolation_2d import KernelInterpolation2D
from pquantlib.math.interpolations.lagrange_interpolation import LagrangeInterpolation
from pquantlib.math.interpolations.multi_cubic_spline import MultiCubicSpline
from pquantlib.math.kernel_functions import GaussianKernel
from pquantlib.math.matrix import matrix_product
from pquantlib.math.matrixutilities.expm import expm
from pquantlib.math.matrixutilities.factor_reduction import factor_reduction
from pquantlib.math.optimization.end_criteria import Type
from pquantlib.testing.reference_reader import load
from tests.outcomes import check, outcome

_CASES: list[dict[str, Any]] = load("java/math/messages")["cases"]
_POINTS: list[float] = next(c["inputs"]["points"] for c in _CASES if c["name"] == "Lagrange")
_M23 = np.ones((2, 3))


def _case(name: str) -> Any:
    return next(c["expected"] for c in _CASES if c["name"] == name)


def _inputs(name: str) -> dict[str, Any]:
    return next(c["inputs"] for c in _CASES if c["name"] == name)


def _function(x: float) -> float:
    return math.exp(0.3 * x) + x * x * x


def _curve(f: Interpolation) -> dict[str, list[float]]:
    return {
        "values": [f(x, allow_extrapolation=True) for x in _POINTS],
        "derivatives": [f.derivative(x, allow_extrapolation=True) for x in _POINTS],
    }


def test_sums_from_the_first_to_the_last() -> None:
    big = np.array([1.0e16, 1.0, -1.0e16])
    actual = {
        "product": dot_product(big, np.ones(3)),
        "accumulated": total(big.tolist()),
        "norm": norm2(np.array([1.0e8, 1.0, 1.0])),
    }
    check(actual, _case("sums"), rel_tol=0.0, abs_tol=0.0)


def test_types_of_end_criteria() -> None:
    assert [str(t) for t in Type] == _case("types of end criteria")
    assert [f"{t}" for t in Type] == _case("types of end criteria")


def test_sizes() -> None:
    actual = {
        "arrays": outcome(lambda: dot_product(np.ones(3), np.ones(2))),
        "matrices": outcome(lambda: matrix_product(_M23, np.ones((2, 2)))),
        "matrix and array": outcome(lambda: matrix_product(_M23, np.ones(2))),
    }
    check(actual, _case("sizes"))


def test_regressions() -> None:
    def regression(x: list[float], y: list[float]) -> dict[str, Any]:
        basis: list[Callable[[float], float]] = [lambda _: 1.0, lambda x: x]
        r = GeneralLinearLeastSquares(x, y, basis)
        return {
            "coefficients": r.coefficients(),
            "residuals": r.residuals(),
            "standard errors": r.standard_errors(),
            "errors": r.error(),
        }

    inputs = _inputs("regressions")
    actual = [outcome(lambda x=x, y=y: regression(x, y)) for x, y in zip(inputs["x"], inputs["y"], strict=True)]
    check(actual, _case("regressions"))


def test_lagrange() -> None:
    def curve(nodes: list[float]) -> dict[str, list[float]]:
        return _curve(LagrangeInterpolation(np.array(nodes), np.array([_function(x) for x in nodes])))

    check([outcome(lambda x=x: curve(x)) for x in _inputs("Lagrange")["nodes"]], _case("Lagrange"))
    f = LagrangeInterpolation(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    assert outcome(lambda: f.primitive(0.5)) == "LagrangeInterpolation primitive is not implemented"
    assert outcome(lambda: f.second_derivative(0.5)) == "LagrangeInterpolation secondDerivative is not implemented"


@pytest.mark.parametrize("case", [c for c in _CASES if c["name"] == "Chebyshev"], ids=lambda c: str(c["inputs"]["n"]))
def test_chebyshev(case: dict[str, Any]) -> None:
    n: int = case["inputs"]["n"]

    def curve() -> dict[str, Any]:
        f = ChebyshevInterpolation(n, _function, PointsType(case["inputs"]["kind"]))
        result: dict[str, Any] = {**_curve(f), "nodes": f.nodes()}
        result["wrong length"] = outcome(lambda: f.update_y(np.zeros(n + 1)))
        y = f.nodes()
        f.update_y(y)
        y[0] = 100.0
        result["updated"] = _curve(f)
        return result

    check(outcome(curve), case["expected"])


def test_kernel_in_two_dimensions() -> None:
    def value(x: list[float], y: list[float], rows: int, columns: int) -> float:
        z = np.ones((columns, rows))
        return KernelInterpolation2D(np.array(x), np.array(y), z, GaussianKernel(0.0, 1.0))(1.5, 1.5)

    x2, y3 = [1.0, 2.0], [1.0, 2.0, 3.0]
    actual = {
        "rows": outcome(lambda: value(x2, y3, 3, 3)),
        "columns": outcome(lambda: value(x2, y3, 2, 2)),
        "both": outcome(lambda: value(x2, y3, 3, 2)),
        "x": outcome(lambda: value([1.0], y3, 1, 3)),
        "y": outcome(lambda: value(x2, [1.0], 2, 1)),
    }
    check(actual, _case("kernel in two dimensions"))


def test_cubic_spline_in_two_dimensions() -> None:
    def value(x: list[float], y: list[float], extrapolate: tuple[bool, bool], point: list[float]) -> float:
        z = np.array([[_function(a) * b + a for b in y] for a in x])
        return MultiCubicSpline([x, y], z, extrapolate)(point)

    four, three, flat = [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 4.0]
    never = (False, False)
    actual = {
        "first dimension": outcome(lambda: value(three, four, never, [2.5, 2.5])),
        "second dimension": outcome(lambda: value(four, three, never, [2.5, 2.5])),
        "first repeated": outcome(lambda: value(flat, four, never, [2.5, 2.5])),
        "second repeated": outcome(lambda: value(four, flat, never, [2.5, 2.5])),
        "extrapolation": [
            {"values": [outcome(lambda e=(x, y), p=p: value(four, four, e, p)) for p in _inputs(name)["points"]]}
            for name in ["cubic spline in two dimensions"]
            for x in (False, True)
            for y in (False, True)
        ],
    }
    expected = _case("cubic spline in two dimensions")
    for case in expected["extrapolation"]:
        del case["x"], case["y"]
    check(actual, expected)


@pytest.mark.parametrize("case", [c for c in _CASES if c["name"] == "autocovariances"])
def test_autocovariances(case: dict[str, Any]) -> None:
    x: list[float] = case["inputs"]["x"]
    lag: int = case["inputs"]["lag"]
    mean, centered = remove_mean(x)

    def run(f: Callable[[list[float], int], list[float]], data: list[float]) -> Any:
        return outcome(lambda: {"values": f(data, lag)})

    actual = {
        "convolutions": run(convolutions, x),
        "covariances": run(autocovariances, x),
        "correlations": run(autocorrelations, x),
        "centered covariances": run(autocovariances, centered),
        "centered correlations": run(autocorrelations, centered),
    }
    expected = case["expected"]
    if lag < len(x):
        check([mean, mean], [expected["centered covariances"]["mean"], expected["centered correlations"]["mean"]])
        check(centered, expected["centered covariances"]["data"])
    check(actual, {k: v if isinstance(v, str) else {"values": v["values"]} for k, v in expected.items()})


def test_matrix_exponential() -> None:
    m = np.array(_inputs("matrix exponential")["matrix"])
    actual = {
        "1, 1e-12": expm(m, 1.0, 1e-12),
        "0.01": expm(m, 0.01),
        "-0.5, 1e-10": expm(m, -0.5, 1e-10),
        "0": expm(m, 0.0),
        "default": expm(m),
        "not square": outcome(lambda: expm(_M23)),
    }
    check(actual, _case("matrix exponential"))


def test_reduction_to_one_factor() -> None:
    inputs = _inputs("reduction to one factor")
    actual = [
        [outcome(lambda m=m, i=i: factor_reduction(np.array(m), i)) for i in inputs["iterations"]]
        for m in inputs["matrices"]
    ]
    check(actual, _case("reduction to one factor"))
