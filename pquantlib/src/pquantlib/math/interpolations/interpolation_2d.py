"""Abstract base for 2-D interpolations.

# C++ parity: ql/math/interpolations/interpolation2d.hpp (v1.42.1) —
# ``class Interpolation2D``.

C++ ``Interpolation2D`` is a PIMPL handle exposing ``value(x, y)``,
``xMin``/``xMax``, ``yMin``/``yMax``, ``locateX``/``locateY``,
``isInRange``, and ``calculate``. The Impl is a templated
``templateImpl<I1, I2, M>`` carrying iterator pairs into externally-owned
x/y sequences and a Matrix view of z.

The Python port collapses this to a concrete abstract class:

- We **copy** ``xs``, ``ys``, and ``z`` into owned numpy arrays at
  construction. Documented divergence (matches the same choice in the
  1-D ``Interpolation`` base).
- ``Extrapolator`` mixin collapses into the ``allow_extrapolation``
  kwarg on ``__call__``.
- ``Impl`` PIMPL hierarchy disappears — each concrete subclass inherits
  directly.

**Indexing convention** (matches C++ ``zData_[j][i]``): the matrix is
indexed as ``z[y_index, x_index]`` — rows are y, columns are x. The
existing ``BilinearInterpolation`` (concrete-only) uses the same
layout, so a ``BilinearInterpolation`` and ``BicubicSpline`` are
drop-in API-compatible.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.closeness import close
from pquantlib.math.matrix import Matrix


class Interpolation2D(ABC):
    """Abstract base for 2-D interpolations indexed as ``z[y, x]``.

    Subclasses must implement ``_value(x, y)``.
    """

    def __init__(self, xs: Array, ys: Array, z: Matrix, *, required_points: int = 2) -> None:
        xs_arr = np.ascontiguousarray(xs, dtype=np.float64)
        ys_arr = np.ascontiguousarray(ys, dtype=np.float64)
        z_arr = np.ascontiguousarray(z, dtype=np.float64)
        qassert.require(
            xs_arr.ndim == 1 and ys_arr.ndim == 1,
            "Interpolation2D requires 1-D xs and ys sequences",
        )
        qassert.require(z_arr.ndim == 2, "Interpolation2D requires a 2-D z matrix")
        qassert.require(
            xs_arr.shape[0] >= required_points,
            f"not enough x points to interpolate: at least {required_points} required, "
            f"{xs_arr.shape[0]} provided",
        )
        qassert.require(
            ys_arr.shape[0] >= required_points,
            f"not enough y points to interpolate: at least {required_points} required, "
            f"{ys_arr.shape[0]} provided",
        )
        self._check_sizes(xs_arr, ys_arr, z_arr)
        self._xs: Array = xs_arr
        self._ys: Array = ys_arr
        self._z: Matrix = z_arr
        self._allow_extrapolation: bool = False

    # ----- public API -----------------------------------------------------

    def __call__(self, x: float, y: float, *, allow_extrapolation: bool = False) -> float:
        self._check_range(x, y, allow_extrapolation)
        return self._value(x, y)

    @property
    def x_min(self) -> float:
        return float(self._xs[0])

    @property
    def x_max(self) -> float:
        return float(self._xs[-1])

    @property
    def y_min(self) -> float:
        return float(self._ys[0])

    @property
    def y_max(self) -> float:
        return float(self._ys[-1])

    @property
    def x_values(self) -> Array:
        """The x abscissae, as a copy.

        # C++ parity: ``Interpolation2D::xValues()`` (interpolation2d.hpp:152),
        # which returns a ``std::vector<Real>`` by value.
        """
        return self._xs.copy()

    @property
    def y_values(self) -> Array:
        """The y abscissae, as a copy.

        # C++ parity: ``Interpolation2D::yValues()`` (interpolation2d.hpp:164).
        """
        return self._ys.copy()

    @property
    def z_data(self) -> Matrix:
        """The grid values, as a copy, indexed ``z[y_index, x_index]``.

        # C++ parity: ``Interpolation2D::zData()`` (interpolation2d.hpp:170).
        # C++ returns a const reference; we copy, matching the 1-D base's
        # ``x_values`` / ``y_values``.
        """
        return self._z.copy()

    def locate_x(self, x: float) -> int:
        """Index ``i`` with ``xs[i] <= x < xs[i+1]``, clamped to ``[0, n-2]``.

        # C++ parity: ``Interpolation2D::templateImpl::locateX``
        # (interpolation2d.hpp:111-122).
        """
        return _locate_1d(self._xs, x)

    def locate_y(self, y: float) -> int:
        """Index ``j`` with ``ys[j] <= y < ys[j+1]``, clamped to ``[0, m-2]``.

        # C++ parity: ``Interpolation2D::templateImpl::locateY``
        # (interpolation2d.hpp:123-134).
        """
        return _locate_1d(self._ys, y)

    def is_in_range(self, x: float, y: float) -> bool:
        x_ok = (self.x_min <= x <= self.x_max) or close(x, self.x_min) or close(x, self.x_max)
        if not x_ok:
            return False
        return (self.y_min <= y <= self.y_max) or close(y, self.y_min) or close(y, self.y_max)

    @property
    def allows_extrapolation(self) -> bool:
        return self._allow_extrapolation

    def enable_extrapolation(self, b: bool = True) -> None:
        self._allow_extrapolation = b

    def update(self) -> None:  # noqa: B027 — intentional default no-op; subclasses override
        """Recompute cached state if the underlying x/y/z data changed.

        Default no-op — subclasses that cache spline coefficients override.
        """

    # ----- hooks for subclasses ------------------------------------------

    @abstractmethod
    def _value(self, x: float, y: float) -> float: ...

    def _check_sizes(self, xs: Array, ys: Array, z: Matrix) -> None:
        """Refuse a matrix without a row for each y and a column for each x."""
        qassert.require(
            z.shape == (ys.shape[0], xs.shape[0]),
            f"z matrix shape {z.shape} does not match (len(ys), len(xs)) = ({ys.shape[0]}, {xs.shape[0]})",
        )

    # ----- helpers --------------------------------------------------------

    def _check_range(self, x: float, y: float, allow_extrapolation: bool) -> None:
        if allow_extrapolation or self._allow_extrapolation:
            return
        qassert.require(
            self.is_in_range(x, y),
            f"interpolation range is [{self.x_min:g}, {self.x_max:g}] x "
            f"[{self.y_min:g}, {self.y_max:g}]: extrapolation at ({x:g}, {y:g}) not allowed",
        )


class Interpolator2D(Protocol):
    """What makes a 2-D interpolation, e.g. ``Bilinear()``: the ``Interpolator2D`` template parameter of C++."""

    def interpolate(self, xs: Array, ys: Array, z: Matrix) -> Interpolation2D: ...


def _locate_1d(values: Array, x: float) -> int:
    """C++ ``locateX`` / ``locateY`` (``Interpolation2D::templateImpl``).

    ``upper_bound(begin, end-1, x) - begin - 1`` with the two boundary clamps:
    below the first abscissa the answer is 0, above the last it is ``n-2``.
    """
    n = values.shape[0]
    if x < float(values[0]):
        return 0
    if x > float(values[-1]):
        return n - 2
    return int(np.searchsorted(values[:-1], x, side="right")) - 1
