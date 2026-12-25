"""Levenberg-Marquardt optimization method.

# C++ parity: ql/math/optimization/levenbergmarquardt.{hpp,cpp} (v1.43).

A thin layer over MINPACK's ``lmdif``, ported in ``lmdif.py``. What it adds:

- a point outside the constraint, or one where a residual is not finite, gets the
  same large penalty in every residual;
- ``Problem.function_value`` is the cost function's own ``value`` at the solution
  (by default the root of the mean square), not the sum of squares MINPACK works
  with;
- the ``Type`` returned is ``StationaryFunctionValue`` for every way MINPACK can
  succeed, whichever of the three tolerances stopped it.

Of the ``EndCriteria`` only ``function_epsilon`` and ``max_iterations`` are used;
the other two tolerances are constructor arguments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.end_criteria import Type
from pquantlib.math.optimization.lmdif import lmdif
from pquantlib.math.optimization.optimization_method import OptimizationMethod

if TYPE_CHECKING:
    from pquantlib.math.optimization.end_criteria import EndCriteria
    from pquantlib.math.optimization.problem import Problem

_PENALTY: Final[float] = 1.0e10


class LevenbergMarquardt(OptimizationMethod):
    """Levenberg-Marquardt nonlinear least-squares method.

    # C++ parity: ``class LevenbergMarquardt``, levenbergmarquardt.hpp:49-68.

    Minimizes the sum of the squares of ``problem.cost_function.values``. The
    Jacobian is a forward difference (order 1) by default. With
    ``use_cost_functions_jacobian`` it is ``CostFunction.jacobian``, whose default
    implementation is a central difference: order 2, at the price of more
    evaluations, which ``Problem.function_evaluation`` does not count.
    """

    __slots__ = ("_epsfcn", "_gtol", "_use_cost_jacobian", "_xtol")

    def __init__(
        self,
        epsfcn: float = 1.0e-8,
        xtol: float = 1.0e-8,
        gtol: float = 1.0e-8,
        use_cost_functions_jacobian: bool = False,
    ) -> None:
        self._epsfcn: float = epsfcn
        self._xtol: float = xtol
        self._gtol: float = gtol
        self._use_cost_jacobian: bool = use_cost_functions_jacobian

    @property
    def epsfcn(self) -> float:
        """Relative error of the residuals; the relative step of the forward
        difference is its square root."""
        return self._epsfcn

    @property
    def xtol(self) -> float:
        """Relative change between two iterates at which to stop."""
        return self._xtol

    @property
    def gtol(self) -> float:
        """Cosine between the residuals and a column of the Jacobian at which to stop."""
        return self._gtol

    @property
    def use_cost_functions_jacobian(self) -> bool:
        """Whether the Jacobian comes from the cost function."""
        return self._use_cost_jacobian

    def minimize(self, problem: Problem, end_criteria: EndCriteria) -> Type:
        """Minimize ``problem``, leaving the solution and its value there.

        # C++ parity: levenbergmarquardt.cpp:38-140.
        """
        problem.reset()
        cost_function = problem.cost_function
        x: Array = problem.current_value.copy()
        n = x.size
        # neither this evaluation nor the last one below is counted by the problem
        m = np.asarray(cost_function.values(x.copy())).size
        initial_jacobian: Matrix = np.zeros((m, n))
        if self._use_cost_jacobian:
            cost_function.jacobian(initial_jacobian, x.copy())

        maxfev = _to_int(end_criteria.max_iterations * (n + 1))
        qassert.require(n > 0, "no variables given")
        qassert.require(m >= n, f"less functions ({m}) than available variables ({n})")
        qassert.require(end_criteria.function_epsilon >= 0.0, "negative f tolerance")
        qassert.require(self._xtol >= 0.0, "negative x tolerance")
        qassert.require(self._gtol >= 0.0, "negative g tolerance")
        qassert.require(maxfev > 0, "null number of evaluations")

        def fcn(at: Array, fvec: Array, iflag: int) -> int:
            # C++ parity: levenbergmarquardt.cpp:142-166.
            point = at.copy()
            if problem.constraint.test(point):
                values = np.asarray(problem.values(point), dtype=np.float64)
                if bool(np.isfinite(values).all()):
                    fvec[:] = values
                    return iflag
            fvec[:] = _PENALTY
            return iflag

        def jac_fcn(at: Array, fjac: Matrix, iflag: int) -> int:
            # C++ parity: levenbergmarquardt.cpp:168-192.
            point = at.copy()
            if problem.constraint.test(point):
                jacobian = np.zeros((m, n))
                cost_function.jacobian(jacobian, point)
                if bool(np.isfinite(jacobian).all()):
                    fjac[:] = jacobian
                    return iflag
            fjac[:] = initial_jacobian
            return iflag

        info = lmdif(
            x,
            np.zeros(m),
            end_criteria.function_epsilon,
            self._xtol,
            self._gtol,
            maxfev,
            self._epsfcn,
            np.zeros(n),
            1,
            100.0,
            0,
            fcn,
            jac_fcn if self._use_cost_jacobian else None,
        ).info

        qassert.require(info != 0, "MINPACK: improper input parameters")
        qassert.require(
            info != 7,
            "MINPACK: xtol is too small. no further improvement in the approximate solution x is possible.",
        )
        qassert.require(
            info != 8,
            "MINPACK: gtol is too small. fvec is orthogonal to the columns of the jacobian to machine precision.",
        )
        ec_type = _TYPES.get(info)
        if ec_type is None:
            qassert.fail(f"unknown MINPACK result: {info}")

        problem.set_current_value(x)
        problem.set_function_value(cost_function.value(x))
        return ec_type


_TYPES: Final[dict[int, Type]] = {
    1: Type.StationaryFunctionValue,
    2: Type.StationaryFunctionValue,
    3: Type.StationaryFunctionValue,
    4: Type.StationaryFunctionValue,
    5: Type.MaxIterations,
    6: Type.FunctionEpsilon,
}


def _to_int(value: int) -> int:
    """Value of a C++ ``Size`` stored in an ``int``.

    C++ keeps the maximum number of evaluations in an ``int``, so that a huge
    ``max_iterations`` wraps around.
    """
    return (value + 2**31) % 2**32 - 2**31
