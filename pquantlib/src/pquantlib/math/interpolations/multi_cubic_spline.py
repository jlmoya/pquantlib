"""Cubic spline interpolation on a rectilinear grid of any dimension.

# C++ parity: ql/math/interpolations/multicubicspline.hpp.

A tensor product of natural cubic splines: the values are collapsed one axis
at a time, from the last to the first, with a spline along the axis.

``values[i_0, ..., i_{n-1}]`` has one index for each axis, in the order of the
grid. In two dimensions this is the transpose of the ``z[y, x]`` of the
interpolations derived from ``Interpolation2D``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix


class MultiCubicSpline:
    """Natural cubic spline in ``len(grid)`` dimensions.

    # C++ parity: ``template <Size i> class MultiCubicSpline``.

    Args:
        grid: the axes, each with at least 4 ascending points.
        values: array with one dimension for each axis.
        extrapolate: for each axis, whether points outside of it are allowed.
            The function is constant there. None is allowed by default.
            The last point of an axis counts as outside.
    """

    def __init__(
        self,
        grid: Sequence[Sequence[float] | np.ndarray | Array],
        values: np.ndarray | Matrix,
        extrapolate: Sequence[bool] = (),
    ) -> None:
        qassert.require(len(grid) > 0, "MultiCubicSpline requires at least one axis")
        axes = [np.array(axis, dtype=np.float64) for axis in grid]
        table = np.array(values, dtype=np.float64)
        shape = tuple(axis.size for axis in axes)
        qassert.require(
            table.shape == shape, f"MultiCubicSpline values shape {table.shape} does not match grid shape {shape}"
        )
        self._axes: list[Array] = axes
        self._values: np.ndarray = table
        self._extrapolate: tuple[bool, ...] = tuple(extrapolate) or (False,) * len(axes)
        self._steps: list[Array] = []
        self._double_steps: list[Array] = []
        for j, axis in enumerate(axes):
            qassert.require(axis.size > 3, f"Dimension {j} : not enough points for interpolation")
            step = np.diff(axis)
            qassert.require(bool((step > 0.0).all()), f"Dimension {j} : invalid data")
            self._steps.append(step)
            self._double_steps.append(2.0 * (axis[2:] - axis[:-2]))
        # the curvatures along the last axis do not depend on the point
        self._curvatures: np.ndarray = _curvatures(self._steps[-1], self._double_steps[-1], table)

    @property
    def n_dim(self) -> int:
        return len(self._axes)

    def axis(self, k: int) -> Array:
        qassert.require(0 <= k < self.n_dim, f"axis index {k} out of range [0, {self.n_dim})")
        return self._axes[k].copy()

    def axis_range(self, k: int) -> tuple[float, float]:
        axis = self.axis(k)
        return float(axis[0]), float(axis[-1])

    def __call__(self, point: float | Sequence[float] | np.ndarray) -> float:
        """Value at a point, a number if there is one axis only."""
        coordinates = np.array(point, dtype=np.float64).ravel().tolist()
        qassert.require(
            len(coordinates) == self.n_dim,
            f"MultiCubicSpline {self.n_dim}-D call expects a point with {self.n_dim} coordinates, not {len(coordinates)}",
        )
        weights = [self._weights(j, x) for j, x in enumerate(coordinates)]
        values, curvatures = self._values, self._curvatures
        for j in reversed(range(self.n_dim)):
            if j < self.n_dim - 1:
                curvatures = _curvatures(self._steps[j], self._double_steps[j], values)
            k, a, b, a2, b2 = weights[j]
            if k == self._axes[j].size - 1:
                values = values[..., k]
            else:
                values = (
                    a * values[..., k] + b * values[..., k + 1] + a2 * curvatures[..., k] + b2 * curvatures[..., k + 1]
                )
        return float(values)

    def _weights(self, j: int, x: float) -> tuple[int, float, float, float, float]:
        """Interval of an axis, and the weights of the values and of the curvatures at its ends.

        # C++ parity: ``set_shared_coefficients``.
        """
        axis = self._axes[j]
        if x < axis[0] or x >= axis[-1]:
            qassert.require(self._extrapolate[j], f"Dimension {j}: extrapolation is not allowed.")
            return (0 if x < axis[0] else axis.size - 1), 1.0, 0.0, 0.0, 0.0
        k = int(np.searchsorted(axis, x, side="right")) - 1
        lower, upper = float(axis[k]), float(axis[k + 1])
        h = upper - lower
        a = (upper - x) / h
        b = (x - lower) / h
        return k, a, b, (a * a * a - a) * h * h / 6.0, (b * b * b - b) * h * h / 6.0


def _curvatures(d: Array, d2: Array, y: np.ndarray) -> np.ndarray:
    """Second derivatives of the natural splines along the last axis of ``y``.

    # C++ parity: ``detail::base_cubic_spline``.
    """
    dim = d.size
    y2 = np.zeros_like(y)
    v = np.zeros_like(y)
    with np.errstate(all="ignore"):
        w = (y[..., 1] - y[..., 0]) / d[0]
        u = (y[..., 2] - y[..., 1]) / d[1]
        y2[..., 1] = -d[1] / d2[0]
        v[..., 1] = 6.0 * (u - w) / d2[0]
        for k in range(2, dim):
            w = (y[..., k + 1] - y[..., k]) / d[k]
            u = (u - w) * 6.0
            t = -y2[..., k - 1] * d[k - 1] - d2[k - 1]
            y2[..., k] = d[k] / t
            v[..., k] = (u + d[k - 1] * v[..., k - 1]) / t
            u = w
        for k in range(dim, 0, -1):
            y2[..., k - 1] = y2[..., k - 1] * y2[..., k] + v[..., k - 1]
    return y2


__all__ = ["MultiCubicSpline"]
