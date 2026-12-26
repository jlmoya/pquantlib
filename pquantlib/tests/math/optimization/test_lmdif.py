"""MINPACK building blocks and ``lmdif`` itself against C++ v1.43.

Reference: migration-harness/references/v143/math/levenbergmarquardt.json
Probe:     migration-harness/cpp/probes/v143_math_levenbergmarquardt/probe.cpp

The port keeps the operation order of lmdif.cpp and the cost functions use only
correctly rounded operations, so the comparison is bit by bit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.lmdif import LmdifCostFunction, enorm, fdjac2, lmdif, lmpar, qrfac, qrsolv
from pquantlib.testing import reference_reader
from tests.math.optimization._lm_cost_functions import Residuals

_CPP: dict[str, list[dict[str, Any]]] = reference_reader.load("v143/math/levenbergmarquardt")


def _by_columns(values: list[float], m: int, n: int) -> Matrix:
    return np.array(values, dtype=np.float64).reshape((m, n), order="F")


def _triangle(case: dict[str, Any], key: str = "r") -> list[list[float]]:
    n = case["n"]
    return [[float(v) for v in case[key][n * j : n * (j + 1)]] for j in range(n)]


def _array(values: list[float]) -> Array:
    return np.array(values, dtype=np.float64)


@pytest.mark.parametrize("case", _CPP["enorm"], ids=lambda c: str(c["x"]))
def test_enorm(case: dict[str, Any]) -> None:
    assert enorm(case["x"]) == case["norm"]


@pytest.mark.parametrize("case", _CPP["qrfac"], ids=lambda c: c["name"])
def test_qrfac(case: dict[str, Any]) -> None:
    m, n = case["m"], case["n"]
    a = _by_columns(case["a"], m, n)
    ipvt, rdiag, acnorm = qrfac(a, case["pivot"])
    assert ipvt == case["ipvt"]
    assert rdiag == case["rdiag"]
    assert acnorm == case["acnorm"]
    np.testing.assert_array_equal(a, _by_columns(case["factored"], m, n))


@pytest.mark.parametrize("case", _CPP["qrsolv"], ids=lambda c: c["name"])
def test_qrsolv(case: dict[str, Any]) -> None:
    r = _triangle(case)
    x, sdiag = qrsolv(r, case["ipvt"], case["diag"], case["qtb"])
    assert x == case["x"]
    assert sdiag == case["sdiag"]
    assert r == _triangle(case, "r_out")


@pytest.mark.parametrize("case", _CPP["lmpar"], ids=lambda c: f"{c['name']}-{c['delta']}-{c['par_in']}")
def test_lmpar(case: dict[str, Any]) -> None:
    par, x = lmpar(
        _triangle(case), case["ipvt"], case["diag"], case["qtb"], float(case["delta"]), float(case["par_in"])
    )
    assert par == case["par"]
    assert x == case["x"]


def _callback(f: Residuals, flags: list[int], abort_at: int) -> LmdifCostFunction:
    """The residuals as ``lmdif`` wants them, noting the flag of every call."""

    def fcn(x: Array, out: Array, iflag: int) -> int:
        flags.append(iflag)
        out[:] = f.values(x)
        return -7 if len(flags) == abort_at else iflag

    return fcn


@pytest.mark.parametrize("case", _CPP["fdjac2"], ids=lambda c: f"{c['function']}-{c['x']}-{c['abort_at']}")
def test_fdjac2(case: dict[str, Any]) -> None:
    f = Residuals(case["function"], False)
    x = _array(case["x"])
    fvec = f.values(x)
    fjac = np.zeros((fvec.size, x.size))
    flags: list[int] = []
    iflag = fdjac2(x, fvec, fjac, 2, case["epsfcn"], _callback(f, flags, case["abort_at"]))
    assert iflag == case["iflag"]
    assert len(flags) == case["calls"]
    np.testing.assert_array_equal(fjac, _by_columns(case["fjac"], fvec.size, x.size))


@pytest.mark.parametrize("case", _CPP["lmdif"], ids=lambda c: c["name"])
def test_lmdif(case: dict[str, Any]) -> None:
    f = Residuals(case["function"], case["analytic"])

    def jacobian(x: Array, out: Matrix, iflag: int) -> int:
        f.jacobian(out, x)
        return iflag

    x = _array(case["start"])
    n = x.size
    fvec = np.zeros(f.values(x).size)
    diag = _array(case["scale"]) if case["scale"] else np.zeros(n)
    flags: list[int] = []
    result = lmdif(
        x,
        fvec,
        case["ftol"],
        case["xtol"],
        case["gtol"],
        case["maxfev"],
        1e-8,
        diag,
        2 if case["scale"] else 1,
        case["factor"],
        case["nprint"],
        _callback(f, flags, case["abort_at"]),
        jacobian if case["analytic"] else None,
    )
    assert result.info == case["info"]
    assert result.nfev == case["nfev"]
    assert flags == case["flags"]
    assert x.tolist() == case["x"]
    assert fvec.tolist() == case["fvec"]
    assert diag.tolist() == case["diag"]
    assert result.ipvt == case["ipvt"]
    assert result.qtf == case["qtf"]
    if result.info > 0:
        assert [result.fjac[i, j] for j in range(n) for i in range(j + 1)] == case["r"]


def test_every_info_code_is_covered() -> None:
    assert {case["info"] for case in _CPP["lmdif"]} == {-7, 0, 1, 2, 3, 4, 5, 6, 7, 8}


def test_enorm_of_long_columns_and_of_lists_agree() -> None:
    """The array version of the norm must not depend on the length it starts at."""
    rng = np.random.default_rng(42)
    for size in (79, 80, 200):
        column = rng.normal(size=size)
        column[3] = 0.0
        a = column.reshape((size, 1)).copy()
        assert qrfac(a, False)[2] == [enorm(column.tolist())]
        column[7] = 1.0e-30  # one of the small components, which have a sum of their own
        column[8] = 1.0e25
        assert qrfac(column.reshape((size, 1)).copy(), False)[2] == [enorm(column.tolist())]


@pytest.mark.parametrize("pivot", [True, False])
def test_the_factorization_does_not_depend_on_who_does_it(pivot: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loops do small matrices and NumPy large ones, with the same digits."""
    rng = np.random.default_rng(42)
    for m, n in ((1, 1), (3, 5), (5, 4), (12, 3), (20, 6)):
        a = rng.normal(size=(m, n))
        a[:, 0] = a[:, -1] * 2.0
        results: list[Any] = []
        for few_residuals in (0, 1000):
            monkeypatch.setattr("pquantlib.math.optimization.lmdif._FEW_RESIDUALS", few_residuals)
            factored = a.copy()
            results.append((qrfac(factored, pivot), factored.tolist()))
        assert results[0] == results[1]
