"""Barycentric Lagrange interpolation.

# C++ parity: ql/math/interpolations/lagrangeinterpolation.hpp.

Berrut and Trefethen, Barycentric Lagrange Interpolation, SIAM Review 46(3), 2004:

    p(x) = sum_i [lambda_i / (x - x_i)] y_i / sum_i [lambda_i / (x - x_i)]
    lambda_i = 1 / prod_{j != i} c (x_i - x_j),  c = 4 / (x_max - x_min)

The factor ``c`` keeps the products near one and cancels in the ratio.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.closeness import close_enough
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.ieee import divide
from pquantlib.math.interpolations.interpolation import Interpolation


class UpdatedYInterpolation(ABC):
    """Interpolation that can be re-evaluated against a fresh y vector.

    # C++ parity: ``class detail::UpdatedYInterpolation``
    # (lagrangeinterpolation.hpp:37-40).

    C++ declares this as an ``Interpolation::Impl`` subclass carrying one
    extra pure virtual, ``updatedValue(const Array&, Real)``, purely so that
    ``LagrangeInterpolation::value(const Array&, Real)`` has something to
    ``static_cast`` its type-erased impl to. The contract itself is real and
    is what the CLV models consume: the expensive part of a barycentric
    Lagrange fit is the weight vector, which depends only on the abscissae,
    so a new set of ordinates can be interpolated without refitting.
    """

    __slots__ = ()

    @abstractmethod
    def updated_value(self, y: Array, x: float) -> float:
        """Interpolate at ``x`` against the ordinates ``y``. C++ ``updatedValue``."""


class LagrangeInterpolation(Interpolation, UpdatedYInterpolation):
    """Barycentric Lagrange interpolation through ``(x, y)``.

    # C++ parity: ``class LagrangeInterpolation : public Interpolation``
    # and ``detail::LagrangeInterpolationImpl``.

    As in C++ the value is NaN at ``x == 0`` if zero is one of the nodes.
    """

    __slots__ = ("_lambda",)

    def __init__(self, x_seq: Array, y_seq: Array) -> None:
        super().__init__(x_seq, y_seq, required_points=2)
        self._lambda: list[float] = []
        self.update()

    def update(self) -> None:
        xs: list[float] = self._xs.tolist()
        scale = divide(4.0, xs[-1] - xs[0])
        self._lambda = []
        for i, x_i in enumerate(xs):
            product = 1.0
            for j, x_j in enumerate(xs):
                if i != j:
                    product *= scale * (x_i - x_j)
            self._lambda.append(divide(1.0, product))

    def _value(self, x: float) -> float:
        return self._interpolate(self._ys, x)

    def updated_value(self, y: Array, x: float) -> float:
        """Interpolate at ``x`` through the same nodes with other ordinates.

        # C++ parity: ``LagrangeInterpolation::value(const Array&, Real)``.
        """
        ys = np.asarray(y, dtype=np.float64)
        n = self._xs.shape[0]
        qassert.require(ys.shape[0] == n, f"y vector length {ys.shape[0]} != node count {n}")
        return self._interpolate(ys, x)

    def value_with(self, y: Array, x: float) -> float:
        """Alias for :meth:`updated_value`, kept for existing callers."""
        return self.updated_value(y, x)

    def updated_values(self, y: Array, x: Array) -> Array:
        """``updated_value`` at every point of ``x``, for many points at once."""
        ys = np.asarray(y, dtype=np.float64)
        n = self._xs.shape[0]
        qassert.require(ys.shape[0] == n, f"y vector length {ys.shape[0]} != node count {n}")
        numerator = np.zeros(x.shape, dtype=np.float64)
        denominator = np.zeros(x.shape, dtype=np.float64)
        at_a_node = np.zeros(x.shape, dtype=np.bool_)
        distance = 20.0 * QL_EPSILON * np.abs(x)
        with np.errstate(all="ignore"):
            for weight, x_i, y_i in zip(self._lambda, self._xs.tolist(), ys.tolist(), strict=True):
                difference = x - x_i
                at_a_node |= np.abs(difference) <= distance
                alpha = weight / difference
                numerator += alpha * y_i
                denominator += alpha
            values = numerator / denominator
        for i in np.flatnonzero(at_a_node).tolist():
            values[i] = self._interpolate(ys, float(x[i]))
        return values

    def _values(self, x: Array) -> Array:
        return self.updated_values(self._ys, x)

    def _interpolate(self, ys: Array, x: float) -> float:
        eps = 10.0 * QL_EPSILON * abs(x)
        index = int(np.searchsorted(self._xs, x - eps, side="left"))
        if index < self._xs.shape[0] and float(self._xs[index]) - x < eps:
            return float(ys[index])
        numerator = 0.0
        denominator = 0.0
        for weight, x_i, y_i in zip(self._lambda, self._xs.tolist(), ys.tolist(), strict=True):
            alpha = divide(weight, x - x_i)
            numerator += alpha * y_i
            denominator += alpha
        return divide(numerator, denominator)

    def _derivative(self, x: float) -> float:
        xs: list[float] = self._xs.tolist()
        ys: list[float] = self._ys.tolist()
        n = d = nd = dd = 0.0
        for i, (weight, x_i, y_i) in enumerate(zip(self._lambda, xs, ys, strict=True)):
            if close_enough(x, x_i):
                p = 0.0
                for j, (other, x_j, y_j) in enumerate(zip(self._lambda, xs, ys, strict=True)):
                    if i != j:
                        p += divide(other, x - x_j) * (y_j - y_i)
                return divide(p, weight)
            alpha = divide(weight, x - x_i)
            alpha_d = divide(-alpha, x - x_i)
            n += alpha * y_i
            d += alpha
            nd += alpha_d * y_i
            dd += alpha_d
        return divide(nd * d - n * dd, d * d)

    def _primitive(self, x: float) -> float:
        del x
        qassert.fail("LagrangeInterpolation primitive is not implemented")

    def _second_derivative(self, x: float) -> float:
        del x
        qassert.fail("LagrangeInterpolation secondDerivative is not implemented")


__all__ = ["LagrangeInterpolation", "UpdatedYInterpolation"]
