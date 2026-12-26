"""``pquantlib.math.ieee`` against numpy, whose numbers follow IEEE 754 as C++ does."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import pquantlib
from pquantlib.math import ieee

_X = (0.0, -0.0, 1.0, -1.0, 2.0, -2.5, 3.0, -3.0, 1e-300, 1e300, -1e300, 710.0, math.inf, -math.inf, math.nan)


@pytest.mark.parametrize(("ours", "theirs"), [(ieee.divide, np.divide), (ieee.power, np.power), (ieee.fmod, np.fmod)])
def test_functions_of_two_numbers(
    ours: Callable[[float, float], float], theirs: Callable[[float, float], float]
) -> None:
    with np.errstate(all="ignore"):
        for a in _X:
            for b in _X:
                np.testing.assert_equal(ours(a, b), float(theirs(a, b)), err_msg=f"{a}, {b}")


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (ieee.exp, np.exp),
        (ieee.expm1, np.expm1),
        (ieee.cosh, np.cosh),
        (ieee.sinh, np.sinh),
        (ieee.log, np.log),
        (ieee.log1p, np.log1p),
        (ieee.log10, np.log10),
        (ieee.sqrt, np.sqrt),
        (ieee.asin, np.arcsin),
        (ieee.acos, np.arccos),
        (ieee.atanh, np.arctanh),
        (ieee.sin, np.sin),
        (ieee.cos, np.cos),
        (ieee.tan, np.tan),
    ],
)
def test_functions_of_one_number(ours: Callable[[float], float], theirs: Callable[[float], float]) -> None:
    with np.errstate(all="ignore"):
        for x in _X:
            np.testing.assert_allclose(ours(x), float(theirs(x)), rtol=1e-15, atol=0.0, err_msg=str(x))


def test_gamma_functions() -> None:
    # C99, F.9.5.3 and F.9.5.4, which C++ takes over; numpy has no gamma function
    poles = (-1.0, -2.0, -3.0)
    assert [ieee.gamma(x) for x in (0.0, -0.0)] == [math.inf, -math.inf]
    assert all(math.isnan(ieee.gamma(x)) for x in (*poles, -math.inf, math.nan))
    assert [ieee.gamma(x) for x in (math.inf, 172.0, 5.0)] == [math.inf, math.inf, 24.0]
    assert [ieee.gamma(x) for x in (1e-310, -1e-310)] == [math.inf, -math.inf]
    assert [ieee.lgamma(x) for x in (0.0, -0.0, *poles, math.inf, -math.inf, 1e306)] == [math.inf] * 8
    assert math.isnan(ieee.lgamma(math.nan))
    assert ieee.lgamma(5.0) == math.lgamma(5.0)


@pytest.mark.parametrize("x", [0.0, 0.3, -2.5, 1.0e6])
def test_sincos(x: float) -> None:
    """One unit in the last place is what the two ways may differ by."""
    sine, cosine = ieee.sincos(x)
    assert abs(sine - math.sin(x)) <= math.ulp(sine)
    assert abs(cosine - math.cos(x)) <= math.ulp(cosine)


@pytest.mark.parametrize("x", [math.inf, -math.inf, math.nan])
def test_sincos_of_no_angle(x: float) -> None:
    assert all(math.isnan(value) for value in ieee.sincos(x))


# Functions of ``math`` that raise where C++ gives an infinity or a NaN.
_RAISING = {
    *("exp", "expm1", "cosh", "sinh", "log", "log1p", "log10", "log2", "sqrt", "asin", "acos", "atanh", "acosh"),
    *("sin", "cos", "tan", "pow", "gamma", "lgamma", "fmod"),
}
# They raise on purpose, or catch the error and say why.
_EXCEPT = {
    "math/ieee.py",
    "math/elementwise.py",  # the same for arrays
    "math/distributions/boost_non_central_chi_squared.py",  # Boost throws where these functions overflow
}


def _catches_what_they_raise(node: ast.Try) -> bool:
    caught = {n.id for h in node.handlers if h.type for n in ast.walk(h.type) if isinstance(n, ast.Name)}
    return {"ArithmeticError", "ValueError"} <= caught


_POWERS_OF_COMPLEX_NUMBERS = {
    "pricingengines/asian/analytic_discr_geom_av_price_heston_engine.py",
    "pricingengines/vanilla/cos_heston_engine.py",
    "pricingengines/vanilla/fft_vanilla_engine.py",
    "pricingengines/vanilla/fft_variance_gamma_engine.py",
    "processes/heston_process.py",
}


def test_source_does_not_use_functions_that_raise() -> None:
    root = Path(pquantlib.__file__).parent
    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root).as_posix()
        if name in _EXCEPT:
            continue
        tree = ast.parse(path.read_text())
        tried = [n for n in ast.walk(tree) if isinstance(n, ast.Try) and _catches_what_they_raise(n)]
        safe = {id(n) for t in tried for statement in t.body for n in ast.walk(statement)}
        for node in ast.walk(tree):
            if id(node) in safe:
                continue
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
                names = [node.attr]
            elif isinstance(node, ast.ImportFrom) and node.module == "math":
                names = [alias.name for alias in node.names]
            else:
                continue
            found += [f"{name}:{node.lineno}: math.{n}" for n in names if n in _RAISING]
    assert not found, "use pquantlib.math.ieee: " + ", ".join(found[:20])


def _is_a_number(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant))


def test_source_does_not_use_the_power_operator_for_real_numbers() -> None:
    # `**` raises where std::pow gives infinity, and gives a complex number for a negative base with a fraction.
    root = Path(pquantlib.__file__).parent
    found = [
        f"{name}:{node.lineno}"
        for path in sorted(root.rglob("*.py"))
        if (name := path.relative_to(root).as_posix()) not in _POWERS_OF_COMPLEX_NUMBERS
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and not _is_a_number(node.left)
    ]
    assert not found, "use ieee.power, or x * x: " + ", ".join(found[:20])
