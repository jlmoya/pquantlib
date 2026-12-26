"""Fractional differential equations and integrals on a uniform grid.

# C++ parity: ql/math/ode/fractionaladams.hpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

from pquantlib import qassert
from pquantlib.math import elementwise, ieee
from pquantlib.math.array import Array
from pquantlib.math.distributions.gamma_function import GammaFunction


def _components(value: float | complex | Array) -> Array:
    """The real numbers that ``value`` consists of. C++ multiplies them with a weight one by one."""
    a = np.asarray(value)
    if np.iscomplexobj(a):
        return a.astype(np.complex128).ravel().view(np.float64)
    return a.astype(np.float64).ravel()


def _restore[T: (float, complex, Array)](components: Array, like: T) -> T:
    """The value of the kind of ``like`` with these components."""
    if isinstance(like, np.ndarray):
        kind = np.complex128 if np.iscomplexobj(like) else np.float64
        return cast(T, components.view(kind).reshape(like.shape))
    if isinstance(like, complex):
        return cast(T, complex(components[0], components[1]))
    return cast(T, float(components[0]))


class FractionalAdams:
    """Predictor-corrector scheme for ``D^alpha y = f(t, y)`` with ``y(0) = y0`` and ``0 < alpha <= 1``.

    # C++ parity: ``template <class T> class FractionalAdams`` (fractionaladams.hpp:54-117).

    ``D^alpha`` is the derivative of Caputo. For ``alpha = 1`` this is the one-step method of Adams, Bashforth and
    Moulton. The derivative depends on the whole past, so the effort grows with the square of the number of steps.
    See K. Diethelm, N.J. Ford and A.D. Freed, A Predictor-Corrector Approach for the Numerical Solution of Fractional
    Differential Equations, Nonlinear Dynamics 29, 3-22 (2002).
    """

    __slots__ = ("_alpha",)

    def __init__(self, alpha: float) -> None:
        qassert.require(0.0 < alpha <= 1.0, f"fractional order alpha ({alpha:g}) must be in (0, 1]")
        self._alpha: float = alpha

    def solve[T: (float, complex, Array)](
        self, ode: Callable[[float, T], T], y0: T, t_max: float, steps: int
    ) -> list[T]:
        """The solution at ``0, t_max / steps, ..., t_max``. Several equations can be solved at once in an array."""
        qassert.require(t_max > 0.0, f"tMax ({t_max:g}) must be positive")
        qassert.require(steps > 0, "at least one step required")

        alpha = self._alpha
        dt = t_max / steps
        dt_alpha = ieee.power(dt, alpha)
        predictor_scale = dt_alpha / GammaFunction.value(alpha + 1.0)
        corrector_scale = dt_alpha / GammaFunction.value(alpha + 2.0)

        k = np.arange(steps + 2, dtype=np.float64)
        powers = elementwise.power(k, alpha)
        higher_powers = powers * k
        # They depend on the distance to the current step only.
        weights = np.empty((steps, 2, 1))
        weights[:, 0, 0] = powers[1:-1] - powers[:-2]
        weights[:, 1, 0] = higher_powers[2:] + higher_powers[:-2] - 2.0 * higher_powers[1:-1]
        first_corrector_weights = higher_powers[:-2] - (k[:-2] - alpha) * powers[1:-1]

        start = _components(y0)
        f = _components(ode(0.0, y0))
        # Both sums of every step. C++ adds up the past at each step; here each new value goes to all later steps, which
        # keeps the order of the additions.
        sums = np.empty((steps, 2, start.size))
        sums[:, 0] = weights[:, 0] * f
        sums[:, 1] = first_corrector_weights[:, np.newaxis] * f
        products = np.empty_like(sums)

        solution = [y0]
        with np.errstate(all="ignore"):
            for n in range(steps):
                t_next = (n + 1) * dt
                predicted = _restore(start + predictor_scale * sums[n, 0], y0)
                y = _restore(start + corrector_scale * (sums[n, 1] + _components(ode(t_next, predicted))), y0)
                solution.append(y)
                f = _components(ode(t_next, y))
                later = steps - 1 - n
                np.multiply(weights[:later], f, out=products[:later])
                sums[n + 1 :] += products[:later]
        return solution


class RiemannLiouvilleWeights:
    """Weights of the Riemann-Liouville integral of order ``alpha`` on a grid with ``steps`` steps.

    # C++ parity: ``class RiemannLiouvilleWeights`` (fractionaladams.hpp:131-196).

    They do not depend on the spacing of the grid and can be used for many integrals.
    """

    __slots__ = ("_alpha", "_gamma", "_steps", "_w")

    def __init__(self, alpha: float, steps: int) -> None:
        qassert.require(alpha >= 0.0, f"integration order alpha ({alpha:g}) must be non-negative")
        qassert.require(steps > 0, "at least one grid step required")
        self._alpha: float = alpha
        self._steps: int = steps
        self._gamma: float = GammaFunction.value(alpha + 2.0)

        powers = elementwise.power(np.arange(steps + 2, dtype=np.float64), alpha + 1.0)
        # From the largest distance to the last value of the grid down to 1. The last value itself has the weight 1.
        w = powers[2:] + powers[:-2] - 2.0 * powers[1:-1]
        w = w[::-1].copy()
        w[0] = powers[steps - 1] - (steps - 1 - alpha) * ieee.power(float(steps), alpha)
        self._w: Array = w

    def alpha(self) -> float:
        return self._alpha

    def integrate[T: (float, complex, Array)](self, y: Sequence[T], dt: float) -> T:
        """The integral up to the end of the grid of a function with the values ``y``."""
        size = len(y)
        qassert.require(
            size == self._steps + 1,
            f"grid size ({size}) does not match the weights ({self._steps + 1} values expected)",
        )
        qassert.require(dt > 0.0, f"grid spacing dt ({dt:g}) must be positive")
        first = y[0]
        values: Any = np.asarray(y)
        rows = _components(values).reshape(size, -1).copy()
        rows[:-1] *= self._w[:, np.newaxis]
        # ``sum`` of numpy does not add from the first to the last.
        total = np.cumsum(rows, axis=0)[-1]
        return _restore(ieee.power(dt, self._alpha) / self._gamma * total, first)


def riemann_liouville_integral[T: (float, complex, Array)](y: Sequence[T], alpha: float, dt: float) -> T:
    """Integral of order ``alpha`` up to the end of a uniform grid, exact for a piecewise linear function.

    # C++ parity: ``riemannLiouvilleIntegral`` (fractionaladams.hpp:216-223).

    ``alpha = 1`` is the trapezoidal rule, and ``alpha = 0`` gives the last value.
    """
    qassert.require(alpha >= 0.0, f"integration order alpha ({alpha:g}) must be non-negative")
    qassert.require(len(y) >= 2, "at least two grid values required")
    qassert.require(dt > 0.0, f"grid spacing dt ({dt:g}) must be positive")
    return RiemannLiouvilleWeights(alpha, len(y) - 1).integrate(y, dt)


__all__ = ["FractionalAdams", "RiemannLiouvilleWeights", "riemann_liouville_integral"]
