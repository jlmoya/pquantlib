"""The calibration that the smile interpolations share.

# C++ parity: ql/math/interpolations/xabrinterpolation.hpp (v1.43).

:class:`XabrInterpolation` is ``detail::XABRInterpolationImpl`` together with its
base ``detail::XABRCoeffHolder``. The C++ template argument ``Model`` is the
``specs`` argument here: an object with the parameter count, the default and
restart values, the map between the admissible region and the whole space, the
strike weights and the bound model.

C++ copies nothing and leaves the first ``update()`` to the caller. The Python
interpolations copy their slice and calibrate in the constructor; ``update()``
calibrates again from the current parameters, as a second C++ call does.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Final, Protocol

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import NULL_REAL, EndCriteria, Type
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.optimization.projected_cost_function import ProjectedCostFunction
from pquantlib.math.randomnumbers.halton import HaltonRsg

_HALTON_SEED: Final[int] = 42


class XabrModelInstance(Protocol):
    """What ``Model::type`` has to offer: a volatility for a strike."""

    def volatility(self, strike: float, /) -> float: ...


class XabrSpecs(Protocol):
    """What the C++ template expects of its ``Model`` argument."""

    def dimension(self) -> int: ...

    def default_values(
        self,
        params: list[float],
        param_is_fixed: list[bool],
        forward: float,
        expiry_time: float,
        add_params: Sequence[float],
    ) -> None: ...

    def guess(
        self,
        values: Array,
        param_is_fixed: Sequence[bool],
        forward: float,
        expiry_time: float,
        r: Sequence[float],
        add_params: Sequence[float],
    ) -> None: ...

    def inverse(
        self,
        y: Array,
        param_is_fixed: Sequence[bool],
        params: Sequence[float],
        forward: float,
    ) -> Array: ...

    def direct(
        self,
        x: Array,
        param_is_fixed: Sequence[bool],
        params: Sequence[float],
        forward: float,
    ) -> Array: ...

    def weight(
        self, strike: float, forward: float, std_dev: float, add_params: Sequence[float]
    ) -> float: ...

    def instance(
        self, t: float, forward: float, params: Sequence[float], add_params: Sequence[float]
    ) -> XabrModelInstance: ...


class XabrInterpolation(Interpolation):
    """Smile model calibrated to the volatilities of one expiry.

    Args:
        specs: the model policy.
        strikes / volatilities: the slice, strikes ascending.
        t: option expiry in year fractions, positive.
        forward: the forward of the slice.
        params: start values; ``NULL_REAL`` asks for the model's default.
        param_is_fixed: parameters to leave alone. A null parameter is always free.
        vega_weighted: weight the residuals with the Black vega.
        end_criteria: default ``EndCriteria(60000, 100, 1e-8, 1e-8, 1e-8)``.
        optimization_method: default ``LevenbergMarquardt(1e-8, 1e-8, 1e-8)``.
        error_accept: no further restart once the error is at or below it.
        use_max_error: judge a fit by the largest residual, not by the weighted error.
        max_guesses: how many starts to try at most.
        add_params: extra model parameters that are not calibrated.
    """

    def __init__(
        self,
        specs: XabrSpecs,
        strikes: Sequence[float] | Array,
        volatilities: Sequence[float] | Array,
        t: float,
        forward: float,
        params: Sequence[float],
        param_is_fixed: Sequence[bool],
        vega_weighted: bool,
        end_criteria: EndCriteria | None,
        optimization_method: OptimizationMethod | None,
        error_accept: float,
        use_max_error: bool,
        max_guesses: int,
        add_params: Sequence[float] = (),
    ) -> None:
        super().__init__(np.asarray(strikes), np.asarray(volatilities), required_points=1)
        dimension = specs.dimension()
        qassert.require(t > 0.0, f"expiry time must be positive: {t:g} not allowed")
        qassert.require(
            len(params) == dimension,
            f"wrong number of parameters ({len(params)}), should be {dimension}",
        )
        qassert.require(
            len(param_is_fixed) == dimension,
            f"wrong number of fixed parameters flags ({len(param_is_fixed)}), "
            f"should be {dimension}",
        )
        self._specs: XabrSpecs = specs
        self._t: float = t
        self._forward: float = forward
        self._params: list[float] = [float(p) for p in params]
        self._param_is_fixed: list[bool] = [
            fixed and p != NULL_REAL
            for fixed, p in zip(param_is_fixed, self._params, strict=True)
        ]
        self._add_params: list[float] = list(add_params)
        specs.default_values(
            self._params, self._param_is_fixed, forward, t, self._add_params
        )
        self._model: XabrModelInstance = self._new_model()

        self._vega_weighted: bool = vega_weighted
        self._optimization_method: OptimizationMethod = (
            optimization_method or LevenbergMarquardt(1e-8, 1e-8, 1e-8)
        )
        self._end_criteria: EndCriteria = end_criteria or EndCriteria(
            60000, 100, 1e-8, 1e-8, 1e-8
        )
        self._error_accept: float = error_accept
        self._use_max_error: bool = use_max_error
        self._max_guesses: int = max_guesses

        n = len(self._xs)
        self._weights: Array = np.full(n, 1.0 / n)
        self._error: float = NULL_REAL
        self._max_error: float = NULL_REAL
        self._xabr_end_criteria: Type = Type.None_
        self.update()

    # --- calibration ------------------------------------------------------

    def update(self) -> None:
        """Calibrate, starting from the current parameters.

        # C++ parity: xabrinterpolation.hpp:129-231.
        """
        self._model = self._new_model()
        if self._vega_weighted:
            self._weights = self._vega_weights()

        if all(self._param_is_fixed):
            self._error = self._interpolation_error()
            self._max_error = self._interpolation_max_error()
            self._xabr_end_criteria = Type.None_
            return

        specs = self._specs
        cost_function = _XabrError(
            self._bind, self._interpolation_squared_error, self._interpolation_errors
        )
        guess = np.array(self._params, dtype=np.float64)
        halton = HaltonRsg(self._param_is_fixed.count(False), _HALTON_SEED)
        best_error = sys.float_info.max
        best_parameters: list[float] = []
        iterations = 0
        while True:
            if iterations > 0:
                draws = halton.next_sequence().value.tolist()
                specs.guess(
                    guess, self._param_is_fixed, self._forward, self._t, draws, self._add_params
                )
                for i, fixed in enumerate(self._param_is_fixed):
                    if fixed:
                        guess[i] = self._params[i]

            start = specs.inverse(guess, self._param_is_fixed, self._params, self._forward)
            projected = ProjectedCostFunction(cost_function, start, self._param_is_fixed)
            problem = Problem(projected, NoConstraint(), projected.project(start))
            end_criteria = self._optimization_method.minimize(problem, self._end_criteria)
            result = specs.direct(
                projected.include(problem.current_value),
                self._param_is_fixed,
                self._params,
                self._forward,
            )
            error = (
                self._interpolation_max_error()
                if self._use_max_error
                else self._interpolation_error()
            )
            if error < best_error:
                best_error = error
                best_parameters = [float(p) for p in result]
                self._xabr_end_criteria = end_criteria
            iterations += 1
            if not (iterations < self._max_guesses and error > self._error_accept):
                break

        self._params[: len(best_parameters)] = best_parameters

        # C++ does not build a model of the best parameters (xabrinterpolation.hpp:225-229).
        # A model that copied its parameters is still the one of the last start here.
        self._error = self._interpolation_error()
        self._max_error = self._interpolation_max_error()

    def _new_model(self) -> XabrModelInstance:
        return self._specs.instance(self._t, self._forward, self._params, self._add_params)

    def _bind(self, x: Array) -> None:
        """Take the parameters behind the free point ``x`` (``XABRError``)."""
        y = self._specs.direct(x, self._param_is_fixed, self._params, self._forward)
        self._params = y.tolist()
        self._model = self._new_model()

    def _vega_weights(self) -> Array:
        weights = np.array(
            [
                self._specs.weight(k, self._forward, ieee.sqrt(v * v * self._t), self._add_params)
                for k, v in zip(self._xs.tolist(), self._ys.tolist(), strict=True)
            ],
            dtype=np.float64,
        )
        total = 0.0
        for w in weights.tolist():
            total += w
        return weights / total

    def _residuals(self) -> Array:
        return np.array(self._volatilities(self._xs.tolist())) - self._ys

    def _interpolation_squared_error(self) -> float:
        total = 0.0
        for e, w in zip(self._residuals().tolist(), self._weights.tolist(), strict=True):
            total += e * e * w
        return total

    def _interpolation_errors(self) -> Array:
        return self._residuals() * np.sqrt(self._weights)

    def _interpolation_error(self) -> float:
        n = len(self._xs)
        return ieee.sqrt(n * self._interpolation_squared_error() / (1 if n == 1 else n - 1))

    def _interpolation_max_error(self) -> float:
        # C++ starts from QL_MIN_REAL, the lowest number, and std::max skips a NaN.
        largest = -sys.float_info.max
        for e in self._residuals().tolist():
            largest = max(largest, abs(e))
        return largest

    # --- Interpolation ----------------------------------------------------

    def _value(self, x: float) -> float:
        return self._model.volatility(x)

    def _volatilities(self, strikes: list[float]) -> list[float]:
        """``_value`` of every strike. A model may have a faster way to them."""
        return [self._value(k) for k in strikes]

    def _primitive(self, x: float) -> float:
        del x
        qassert.fail("XABR primitive not implemented")

    def _derivative(self, x: float) -> float:
        del x
        qassert.fail("XABR derivative not implemented")

    def _second_derivative(self, x: float) -> float:
        del x
        qassert.fail("XABR secondDerivative not implemented")

    # --- inspectors -------------------------------------------------------

    def value(self, strike: float) -> float:
        """The volatility at any strike, C++ ``operator()(strike, true)``."""
        return self._value(strike)

    def expiry(self) -> float:
        return self._t

    def forward(self) -> float:
        return self._forward

    def rms_error(self) -> float:
        """``sqrt(n * sum(w_i * e_i^2) / (n - 1))``, C++ ``rmsError``."""
        return self._error

    def max_error(self) -> float:
        """The largest residual, without the weights. C++ ``maxError``."""
        return self._max_error

    def interpolation_weights(self) -> Array:
        """The weights of the strikes, which add up to one."""
        return self._weights.copy()

    def end_criteria(self) -> Type:
        """Why the best fit stopped; ``None_`` if no parameter was free."""
        return self._xabr_end_criteria

    def converged(self) -> bool:
        """Whether the best fit stopped before it ran out of iterations."""
        return self._xabr_end_criteria != Type.MaxIterations


class _XabrError(CostFunction):
    """# C++ parity: ``XABRInterpolationImpl::XABRError`` (xabrinterpolation.hpp:265-291)."""

    def __init__(
        self,
        bind: Callable[[Array], None],
        squared_error: Callable[[], float],
        errors: Callable[[], Array],
    ) -> None:
        self._bind: Callable[[Array], None] = bind
        self._squared_error: Callable[[], float] = squared_error
        self._errors: Callable[[], Array] = errors

    def value(self, x: Array) -> float:
        self._bind(x)
        return self._squared_error()

    def values(self, x: Array) -> Array:
        self._bind(x)
        return self._errors()


__all__ = ["XabrInterpolation", "XabrModelInstance", "XabrSpecs"]
