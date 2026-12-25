"""Interpolation of a volatility curve by a fitted abcd form.

# C++ parity: ql/math/interpolations/abcdinterpolation.hpp (v1.43).

The value at ``t`` is the average (Black) volatility over ``[0, t]`` of the
instantaneous volatility ``(a + b s) e^{-c s} + d``, not that volatility itself.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from pquantlib import qassert
from pquantlib.math.abcd_math_function import AbcdMathFunction
from pquantlib.math.array import Array
from pquantlib.math.interpolations.abcd_calibration import AbcdCalibration
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.optimization.end_criteria import NULL_REAL, EndCriteria, Type
from pquantlib.math.optimization.optimization_method import OptimizationMethod


class AbcdCoeffHolder:
    """The coefficients, whether they are fixed, and the results of the fit.

    # C++ parity: ``class detail::AbcdCoeffHolder``.

    A null parameter takes its default value and is never fixed. What is
    validated are the arguments, not the values that replace the null ones.
    """

    __slots__ = (
        "a",
        "a_is_fixed",
        "abcd_end_criteria",
        "b",
        "b_is_fixed",
        "c",
        "c_is_fixed",
        "d",
        "d_is_fixed",
        "error",
        "k",
        "max_error",
    )

    def __init__(
        self,
        a: float,
        b: float,
        c: float,
        d: float,
        a_is_fixed: bool,
        b_is_fixed: bool,
        c_is_fixed: bool,
        d_is_fixed: bool,
    ) -> None:
        self.a: float = -0.06 if a == NULL_REAL else a
        self.b: float = 0.17 if b == NULL_REAL else b
        self.c: float = 0.54 if c == NULL_REAL else c
        self.d: float = 0.17 if d == NULL_REAL else d
        self.a_is_fixed: bool = a_is_fixed and a != NULL_REAL
        self.b_is_fixed: bool = b_is_fixed and b != NULL_REAL
        self.c_is_fixed: bool = c_is_fixed and c != NULL_REAL
        self.d_is_fixed: bool = d_is_fixed and d != NULL_REAL
        self.k: list[float] = []
        self.error: float = NULL_REAL
        self.max_error: float = NULL_REAL
        self.abcd_end_criteria: Type = Type.None_
        AbcdMathFunction.validate(a, b, c, d)


class AbcdInterpolation(Interpolation):
    """Fit of ``(a, b, c, d)`` to times and volatilities.

    # C++ parity: ``class AbcdInterpolation``. The arguments after the data are
    # those of :class:`AbcdCalibration`.

    A second :meth:`update` starts from the result of the first. Without the
    first one, which ``update=False`` leaves out, there is no value.
    """

    def __init__(
        self,
        x_seq: Array,
        y_seq: Array,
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
        update: bool = True,
    ) -> None:
        super().__init__(x_seq, y_seq, required_points=2)
        self._coeffs: AbcdCoeffHolder = AbcdCoeffHolder(
            a, b, c, d, a_is_fixed, b_is_fixed, c_is_fixed, d_is_fixed
        )
        self._vega_weighted: bool = vega_weighted
        self._end_criteria: EndCriteria | None = end_criteria
        self._optimization_method: OptimizationMethod | None = optimization_method
        self._calibrator: AbcdCalibration | None = None
        if update:
            self.update()

    def update(self) -> None:
        coeffs = self._coeffs
        times, black_vols = self._xs.tolist(), self._ys.tolist()
        calibrator = self._calibrator = AbcdCalibration(
            times,
            black_vols,
            coeffs.a,
            coeffs.b,
            coeffs.c,
            coeffs.d,
            coeffs.a_is_fixed,
            coeffs.b_is_fixed,
            coeffs.c_is_fixed,
            coeffs.d_is_fixed,
            self._vega_weighted,
            self._end_criteria,
            self._optimization_method,
        )
        calibrator.compute()
        coeffs.a = calibrator.a()
        coeffs.b = calibrator.b()
        coeffs.c = calibrator.c()
        coeffs.d = calibrator.d()
        coeffs.k = calibrator.k(times, black_vols)
        coeffs.error = calibrator.error()
        coeffs.max_error = calibrator.max_error()
        coeffs.abcd_end_criteria = calibrator.end_criteria()

    def _value(self, x: float) -> float:
        qassert.require(x >= 0.0, f"time must be non negative: {x:g} not allowed")
        if self._calibrator is None:
            # C++ dereferences a null pointer here
            qassert.fail("the abcd interpolation has not been updated yet")
        return self._calibrator.value(x)

    def _primitive(self, x: float) -> float:
        del x
        qassert.fail("Abcd primitive not implemented")

    def _derivative(self, x: float) -> float:
        del x
        qassert.fail("Abcd derivative not implemented")

    def _second_derivative(self, x: float) -> float:
        del x
        qassert.fail("Abcd secondDerivative not implemented")

    # --- inspectors -------------------------------------------------------

    @property
    def coeffs(self) -> AbcdCoeffHolder:
        """The state of the fit, private in C++."""
        return self._coeffs

    def a(self) -> float:
        return self._coeffs.a

    def b(self) -> float:
        return self._coeffs.b

    def c(self) -> float:
        return self._coeffs.c

    def d(self) -> float:
        return self._coeffs.d

    def k(self) -> list[float]:
        """For each time, the factor that makes the fit match the volatility."""
        return list(self._coeffs.k)

    def k_at(self, t: float, x_seq: Array) -> float:
        """The factor at ``t``, linear between the times ``x_seq``. C++ ``k(t, xBegin, xEnd)``."""
        return LinearInterpolation(x_seq, np.array(self._coeffs.k))(t)

    def rms_error(self) -> float:
        return self._coeffs.error

    def max_error(self) -> float:
        return self._coeffs.max_error

    def end_criteria(self) -> Type:
        """Why the fit stopped; ``None_`` if no parameter was free."""
        return self._coeffs.abcd_end_criteria


class Abcd:
    """Factory of abcd interpolations.

    # C++ parity: ``class Abcd``.
    """

    global_: bool = True
    required_points: int = 2

    def __init__(
        self,
        a: float,
        b: float,
        c: float,
        d: float,
        a_is_fixed: bool,
        b_is_fixed: bool,
        c_is_fixed: bool,
        d_is_fixed: bool,
        vega_weighted: bool = False,
        end_criteria: EndCriteria | None = None,
        optimization_method: OptimizationMethod | None = None,
    ) -> None:
        self._parameters: Final = (a, b, c, d, a_is_fixed, b_is_fixed, c_is_fixed, d_is_fixed)
        self._vega_weighted: bool = vega_weighted
        self._end_criteria: EndCriteria | None = end_criteria
        self._optimization_method: OptimizationMethod | None = optimization_method

    def interpolate(self, x_seq: Array, y_seq: Array, update: bool = True) -> AbcdInterpolation:
        """Interpolation of the given data, fitted unless ``update`` is false."""
        return AbcdInterpolation(
            x_seq,
            y_seq,
            *self._parameters,
            self._vega_weighted,
            self._end_criteria,
            self._optimization_method,
            update,
        )


__all__ = ["Abcd", "AbcdCoeffHolder", "AbcdInterpolation"]
