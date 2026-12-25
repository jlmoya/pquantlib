"""Fit of Rebonato's abcd form to a curve of Black volatilities.

# C++ parity: ql/termstructures/volatility/abcdcalibration.{hpp,cpp} (v1.43).

:class:`AbcdError` and :class:`AbcdParametersTransformation` are private
nested classes in C++.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.math.abcd_math_function import AbcdMathFunction
from pquantlib.math.array import Array
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import CostFunction, ParametersTransformation
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.optimization.projected_cost_function import ProjectedCostFunction
from pquantlib.pricingengines._ieee_arithmetic import div, exp, log, sqrt
from pquantlib.termstructures.volatility.abcd import abcd_black_volatility


class AbcdCalibration:
    """Calibrator of ``(a, b, c, d)``. Nothing is fitted before :meth:`compute`.

    # C++ parity: ``class AbcdCalibration``.

    Args:
        t / black_vols: the times and the market volatilities.
        a, b, c, d: the start of the fit.
        a_is_fixed, b_is_fixed, c_is_fixed, d_is_fixed: parameters to leave alone.
        vega_weighted: weight the errors with the vega at the money.
        end_criteria: default ``EndCriteria(10000, 1000, 1e-8, 0.3e-4, 0.3e-4)``.
        optimization_method: default ``LevenbergMarquardt(1e-8, 1e-8, 1e-8)``.
    """

    def __init__(
        self,
        t: Sequence[float],
        black_vols: Sequence[float],
        a: float = -0.06,
        b: float = 0.17,
        c: float = 0.54,
        d: float = 0.17,
        a_is_fixed: bool = False,
        b_is_fixed: bool = False,
        c_is_fixed: bool = False,
        d_is_fixed: bool = False,
        vega_weighted: bool = False,
        end_criteria: EndCriteria | None = None,
        optimization_method: OptimizationMethod | None = None,
    ) -> None:
        AbcdMathFunction.validate(a, b, c, d)
        _require_same_length(t, black_vols)
        self._times: list[float] = [float(x) for x in t]
        self._black_vols: list[float] = [float(v) for v in black_vols]
        self._a: float = a
        self._b: float = b
        self._c: float = c
        self._d: float = d
        self._is_fixed: list[bool] = [a_is_fixed, b_is_fixed, c_is_fixed, d_is_fixed]
        self._vega_weighted: bool = vega_weighted
        n = len(self._times)
        self._weights: list[float] = [1.0 / n] * n if n > 0 else []
        self._optimization_method: OptimizationMethod = optimization_method or LevenbergMarquardt(
            1.0e-8, 1.0e-8, 1.0e-8, False
        )
        self._end_criteria: EndCriteria = end_criteria or EndCriteria(10000, 1000, 1.0e-8, 0.3e-4, 0.3e-4)
        self._abcd_end_criteria: Type = Type.None_

    def compute(self) -> None:
        """Fit the free parameters, starting from the current ones."""
        if self._vega_weighted:
            self._weights = self._vega_weights()
        if all(self._is_fixed):
            self._abcd_end_criteria = Type.None_
            return

        transformation = AbcdParametersTransformation()
        start = transformation.inverse(np.array([self._a, self._b, self._c, self._d]))
        cost_function = ProjectedCostFunction(AbcdError(self, transformation), start, self._is_fixed)
        problem = Problem(cost_function, NoConstraint(), cost_function.project(start))
        self._abcd_end_criteria = self._optimization_method.minimize(problem, self._end_criteria)
        result = transformation.direct(cost_function.include(problem.current_value))
        # C++ validates the last point it tried, not the result
        AbcdMathFunction.validate(self._a, self._b, self._c, self._d)
        self.set_parameters(*result.tolist())

    def _vega_weights(self) -> list[float]:
        derivative = CumulativeNormalDistribution().derivative
        weights = [
            derivative(0.5 * sqrt(v * v * t)) for t, v in zip(self._times, self._black_vols, strict=True)
        ]
        total = 0.0
        for w in weights:
            total += w
        return [w / total for w in weights]

    def set_parameters(self, a: float, b: float, c: float, d: float) -> None:
        """Take trial parameters, which nobody validates. For :class:`AbcdError`."""
        self._a = a
        self._b = b
        self._c = c
        self._d = d

    def a(self) -> float:
        return self._a

    def b(self) -> float:
        return self._b

    def c(self) -> float:
        return self._c

    def d(self) -> float:
        return self._d

    def value(self, t: float) -> float:
        """The Black volatility of the model for the expiry ``t``."""
        return abcd_black_volatility(t, self._a, self._b, self._c, self._d)

    def k(self, t: Sequence[float], black_vols: Sequence[float]) -> list[float]:
        """The factors that make the model match the volatilities."""
        _require_same_length(t, black_vols)
        return [div(float(v), self.value(float(x))) for x, v in zip(t, black_vols, strict=True)]

    def error(self) -> float:
        """``sqrt(n * sum(w_i * e_i^2) / (n - 1))`` for the current parameters."""
        squared_error = 0.0
        for difference, weight in zip(self._differences(), self._weights, strict=True):
            squared_error += difference * difference * weight
        n = len(self._times)
        return sqrt(div(n * squared_error, float(n - 1)))

    def max_error(self) -> float:
        """The largest ``|e_i|``, without the weights."""
        # C++ starts from QL_MIN_REAL, the lowest number
        return max([-sys.float_info.max, *(abs(difference) for difference in self._differences())])

    def errors(self) -> list[float]:
        """``e_i * sqrt(w_i)`` for the current parameters."""
        return [
            difference * sqrt(weight)
            for difference, weight in zip(self._differences(), self._weights, strict=True)
        ]

    def _differences(self) -> list[float]:
        return [self.value(t) - v for t, v in zip(self._times, self._black_vols, strict=True)]

    def end_criteria(self) -> Type:
        """Why the fit stopped; ``None_`` if no parameter was free."""
        return self._abcd_end_criteria


def _require_same_length(t: Sequence[float], black_vols: Sequence[float]) -> None:
    qassert.require(
        len(black_vols) == len(t),
        f"mismatch between number of times ({len(t)}) and blackVols ({len(black_vols)})",
    )


class AbcdParametersTransformation(ParametersTransformation):
    """Map between all of R^4 and the parameters with ``c > 0``, ``d > 0`` and ``a + d > 0``."""

    def direct(self, x: Array) -> Array:
        """Constrained parameters from unconstrained ones."""
        d = exp(float(x[3]))
        return np.array([exp(float(x[0])) - d, float(x[1]), exp(float(x[2])), d])

    def inverse(self, x: Array) -> Array:
        """Unconstrained parameters from constrained ones."""
        return np.array([log(float(x[0]) + float(x[3])), float(x[1]), log(float(x[2])), log(float(x[3]))])


class AbcdError(CostFunction):
    """Error of a calibration, which takes over every parameter set that is tried."""

    def __init__(
        self, calibration: AbcdCalibration, transformation: AbcdParametersTransformation | None = None
    ) -> None:
        self._abcd: AbcdCalibration = calibration
        self._transformation: AbcdParametersTransformation = transformation or AbcdParametersTransformation()

    def value(self, x: Array) -> float:
        self._abcd.set_parameters(*self._transformation.direct(x).tolist())
        return self._abcd.error()

    def values(self, x: Array) -> Array:
        self._abcd.set_parameters(*self._transformation.direct(x).tolist())
        return np.array(self._abcd.errors())


__all__ = ["AbcdCalibration", "AbcdError", "AbcdParametersTransformation"]
