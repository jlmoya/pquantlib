"""Fractional Adams scheme, Riemann-Liouville integral and exponential approximation of the fractional kernel.

Reference: migration-harness/references/java/math/ode/fractional.json
Probe:     migration-harness/cpp/probes/java/math/ode/fractional_probe.cpp

``test_fractional_adams_scheme``, ``test_riemann_liouville_integral``, ``test_riemann_liouville_weight_reuse`` and
``test_fractional_kernel_approximation`` are the cases of test-suite/roughhestonmodel.cpp (v1.44.1) with these names.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.gamma_function import GammaFunction
from pquantlib.math.ode.fractional_adams import (
    FractionalAdams,
    RiemannLiouvilleWeights,
    riemann_liouville_integral,
)
from pquantlib.math.ode.fractional_kernel_approximation import FractionalKernelApproximation
from pquantlib.testing import reference_reader, tolerance

_CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/math/ode/fractional")["cases"]
}
_gamma = GammaFunction.value


def _tight(calculated: float | complex, expected: float | list[float], steps: int = 0) -> None:
    """Many steps make the weights differences of large powers, so then more than the last digits of ``pow`` are lost."""
    parts = [calculated.real, calculated.imag] if isinstance(calculated, complex) else [calculated]
    for part, reference in zip(parts, expected if isinstance(expected, list) else [expected], strict=True):
        if steps < 100:
            tolerance.tight(part, reference)
        else:
            tolerance.custom(
                part,
                reference,
                abs_tol=1e-14,
                rel_tol=1.2e-10,
                reason="C++ moves by 1.1e-10 when half of its powers change in the last bit",
            )


def _nonlinear(t: float, y: float) -> float:
    return 1.3 * t - y * (1.0 - 0.4 * y)


def _riccati(_: float, y: complex) -> complex:
    return complex(-0.45, 0.3) + (complex(-0.8, -0.35) + 0.08 * y) * y


@pytest.mark.parametrize("index", range(9))
def test_adams_matches_cpp(index: int) -> None:
    case = _CASES["adams real"][index]
    solution = FractionalAdams(case["alpha"]).solve(_nonlinear, 0.7, 1.7, case["steps"])
    assert len(solution) == case["steps"] + 1
    for calculated, expected in zip(solution, case["y"], strict=True):
        _tight(calculated, expected)

    case = _CASES["adams complex"][index]
    complex_solution = FractionalAdams(case["alpha"]).solve(_riccati, complex(0.1, -0.2), 1.7, case["steps"])
    for z, expected in zip(complex_solution, case["y"], strict=True):
        _tight(z, expected)


def test_equations_in_an_array_are_solved_as_alone() -> None:
    """Bit by bit, whatever the number of equations is."""

    def many(t: float, y: Array) -> Array:
        return 1.3 * t - y * (1.0 - 0.4 * y)

    starts = np.array([0.7, -0.2, 0.0])
    together = FractionalAdams(0.6).solve(many, starts, 1.7, 40)
    for i, start in enumerate(starts.tolist()):
        alone = FractionalAdams(0.6).solve(_nonlinear, start, 1.7, 40)
        assert [float(y[i]) for y in together] == alone


def test_fractional_adams_scheme() -> None:
    # D^a y = Gamma(5) / Gamma(5 - a) t^(4 - a) + t^4 - y has the solution t^4
    alpha = 0.6
    g = _gamma(5.0) / _gamma(5.0 - alpha)
    ends: list[float | complex] = []

    def max_error(steps: int) -> float:
        y = FractionalAdams(alpha).solve(
            lambda t, x: g * math.pow(t, 4 - alpha) + t * t * t * t - x, 0.0, 1.0, steps
        )
        ends.append(y[-1])
        return max(abs(v - (i * 1.0 / steps) ** 4) for i, v in enumerate(y))

    coarse, fine = max_error(100), max_error(200)
    assert fine <= 3e-4
    assert coarse / fine >= 2.2

    # y' = -y has the Mittag-Leffler function as its solution
    expected = 0.0
    for k in range(100):
        expected += (1.0 if k % 2 == 0 else -1.0) / _gamma(alpha * k + 1.0)
    w = FractionalAdams(alpha).solve(lambda _, x: -x, 1.0, 1.0, 400)
    ends.append(w[-1])
    assert __import__('tolspy3').under((w[-1]), (expected), (1e-4), False, 'pquantlib/tests/math/ode/test_fractional.py:111')

    z_expected, term = 0j, 1 + 0j
    for k in range(100):
        z_expected += term / _gamma(alpha * k + 1.0)
        term *= 1.5j
    z = FractionalAdams(alpha).solve(lambda _, x: 1.5j * x, 1 + 0j, 1.0, 400)
    ends.append(z[-1])
    assert __import__('tolspy3').under((z[-1]), (z_expected), (1e-4), False, 'pquantlib/tests/math/ode/test_fractional.py:119')

    for calculated, reference in zip(ends, _CASES["adams scheme"], strict=True):
        _tight(calculated, reference, 400)


def test_riemann_liouville_integral() -> None:
    # I^a t^p = Gamma(p + 1) / Gamma(p + 1 + a) t^(p + a)
    steps, t_max = 500, 2.0
    dt = t_max / steps
    references = iter(_CASES["integrals of powers"])
    for p in (1.0, 2.0, 3.0):
        y = [math.pow(i * dt, p) for i in range(steps + 1)]
        z = [(1 + 1j) * v for v in y]
        accuracy = 1e-12 if p == 1.0 else 5e-5
        for a in (0.0, 0.25, 0.6, 1.0):
            calculated = riemann_liouville_integral(y, a, dt)
            expected = _gamma(p + 1.0) / _gamma(p + 1.0 + a) * math.pow(t_max, p + a)
            assert __import__('tolspy3').under((calculated), (expected), (accuracy), False, 'pquantlib/tests/math/ode/test_fractional.py:137')
            assert __import__('tolspy3').under((riemann_liouville_integral(z, a, dt)), ((1 + 1j) * expected), (accuracy), False, 'pquantlib/tests/math/ode/test_fractional.py:138')
            tolerance.tight(calculated, next(references))


def test_riemann_liouville_weight_reuse() -> None:
    references = iter(_CASES["riemann liouville"])
    for steps in (1, 2, 256):
        xs = [i / steps for i in range(steps + 1)]
        y = [math.exp(-0.7 * x) * (1.0 + x * x) for x in xs]
        z = [complex(v, math.sin(37.0 * x)) for v, x in zip(y, xs, strict=True)]
        for alpha in (0.0, 0.25, 1.0, 2.5):
            reused = RiemannLiouvilleWeights(alpha, steps)
            for dt in (1e-3, 0.5):
                calculated = reused.integrate(y, dt)
                assert calculated == riemann_liouville_integral(y, alpha, dt)
                calculated_z = reused.integrate(z, dt)
                assert calculated_z == riemann_liouville_integral(z, alpha, dt)

                case = next(references)
                assert (case["steps"], case["dt"]) == (steps, dt)
                _tight(calculated, case["real"], steps)
                _tight(calculated_z, case["complex"], steps)
                assert reused.alpha() == case["order"] == alpha

    # The order 1 is the trapezoidal rule.
    steps, dt = 64, 0.01
    y = [1.0 + math.sin(i) for i in range(steps + 1)]
    trapezoid = 0.5 * (y[0] + y[steps])
    for v in y[1:steps]:
        trapezoid += v
    trapezoid *= dt
    assert __import__('tolspy3').under((RiemannLiouvilleWeights(1.0, steps).integrate(y, dt)), (trapezoid), (1e-12 * trapezoid), False, 'pquantlib/tests/math/ode/test_fractional.py:169')

    for refused in (
        lambda: RiemannLiouvilleWeights(0.6, 0),
        lambda: RiemannLiouvilleWeights(-1e-8, steps),
        lambda: RiemannLiouvilleWeights(0.6, steps - 1).integrate(y, dt),
        lambda: RiemannLiouvilleWeights(0.6, steps).integrate(y, 0.0),
    ):
        with pytest.raises(LibraryException):
            refused()


@pytest.mark.parametrize("index", range(54))
def test_kernel_matches_cpp(index: int) -> None:
    case = _CASES["kernel"][index]
    kernel = FractionalKernelApproximation(case["alpha"], case["n"], case["tMax"])
    assert kernel.size() == case["size"]
    for calculated, expected in zip(kernel.weights().tolist(), case["weights"], strict=True):
        tolerance.tight(calculated, expected)
    for calculated, expected in zip(kernel.rates().tolist(), case["rates"], strict=True):
        tolerance.tight(calculated, expected)
    for t, expected in zip((0.0, 1e-4, 0.1, 1.0, 3.0), case["values"], strict=True):
        tolerance.tight(kernel(t), expected)


def _l1_error(kernel: FractionalKernelApproximation, alpha: float, t_max: float) -> float:
    """Relative error on (0, t_max]. The nodes are dense next to the singularity."""
    m, q = 6, 4000
    error = 0.0
    for j in range(q):
        u = (j + 0.5) / q
        t = t_max * math.pow(u, m)
        weight = t_max * m * math.pow(u, m - 1) / q
        error += weight * abs(kernel(t) - math.pow(t, alpha - 1.0) / _gamma(alpha))
    return error / (math.pow(t_max, alpha) / _gamma(1.0 + alpha))


def test_fractional_kernel_approximation() -> None:
    t_max = 1.0
    for hurst in (0.05, 0.1, 0.3):
        alpha = hurst + 0.5
        previous_error = QL_MAX_REAL
        for n in (10, 20, 40, 80):
            kernel = FractionalKernelApproximation(alpha, n, t_max)
            assert kernel.size() == n
            assert np.all(kernel.weights() >= 0.0)
            assert np.all(kernel.rates() >= 0.0)
            assert np.all(np.diff(kernel.rates()) > 0.0)
            error = _l1_error(kernel, alpha, t_max)
            assert error <= previous_error / 1.7
            previous_error = error

    # For alpha = 1 the first interval holds the whole mass.
    classical = FractionalKernelApproximation(1.0, 20, t_max)
    accuracy = 10 * QL_EPSILON
    assert __import__('tolspy3').under((float(classical.weights()[0])), (1.0), (accuracy), False, 'pquantlib/tests/math/ode/test_fractional.py:224')
    assert classical.rates()[0] == 0.0
    assert np.all(np.abs(classical.weights()[1:]) <= accuracy)
    for t in (0.1, 0.5, 1.0):
        assert __import__('tolspy3').under((classical(t)), (1.0), (accuracy), False, 'pquantlib/tests/math/ode/test_fractional.py:228')


def _decay(_: float, x: float) -> float:
    return -x


_FIVE: Final[list[float]] = [1.0] * 5

_REFUSED: Final[dict[str, Callable[[], object]]] = {
    "adams order zero": lambda: FractionalAdams(0.0),
    "adams order above one": lambda: FractionalAdams(1.0123456789),
    "adams order nan": lambda: FractionalAdams(math.nan),
    "adams time": lambda: FractionalAdams(0.5).solve(_decay, 1.0, 0.0, 10),
    "adams steps": lambda: FractionalAdams(0.5).solve(_decay, 1.0, 1.0, 0),
    "weights order": lambda: RiemannLiouvilleWeights(-1e-8, 64),
    "weights steps": lambda: RiemannLiouvilleWeights(0.6, 0),
    "weights grid": lambda: RiemannLiouvilleWeights(0.6, 63).integrate(_FIVE, 0.01),
    "weights spacing": lambda: RiemannLiouvilleWeights(0.6, 4).integrate(_FIVE, 0.0),
    "integral order": lambda: riemann_liouville_integral(_FIVE, -0.5, 0.0),
    "integral values": lambda: riemann_liouville_integral([1.0], 0.5, 0.0),
    "integral spacing": lambda: riemann_liouville_integral(_FIVE, 0.5, -0.1),
    "kernel time": lambda: FractionalKernelApproximation(2.0, 0, 0.0),
    "kernel factors": lambda: FractionalKernelApproximation(2.0, 0, 1.0),
    "kernel order": lambda: FractionalKernelApproximation(1.0123456789, 2, 1.0),
    "kernel infinite time": lambda: FractionalKernelApproximation(0.6, 2, math.inf),
}


@pytest.mark.parametrize("name", _REFUSED)
def test_messages_match_cpp(name: str) -> None:
    with pytest.raises(LibraryException) as error:
        _REFUSED[name]()
    assert str(error.value) == _CASES[name]
