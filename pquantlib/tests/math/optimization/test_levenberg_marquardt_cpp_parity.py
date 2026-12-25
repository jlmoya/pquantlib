"""``LevenbergMarquardt`` against C++ v1.43.

References:

- ``v143/math/levenbergmarquardt``, section ``minimize`` (probe
  v143_math_levenbergmarquardt): forward differences, the cost function's own
  Jacobian by central differences and an analytic one, with and without
  constraints, plus every error message. Its cost functions are correctly
  rounded, so solutions and evaluation counts are compared bit by bit.
- ``v143/math/optimization``, block D (probe v143_math_optimization): the
  exponential fit, including its iterates one by one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.optimization.constraint import (
    BoundaryConstraint,
    Constraint,
    NoConstraint,
    PositiveConstraint,
)
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import NULL_REAL, EndCriteria, Type
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.problem import Problem
from pquantlib.testing import reference_reader, tolerance
from tests.math.optimization._cpp_cost_functions import (
    ExpFitResiduals,
    RosenbrockResiduals,
)
from tests.math.optimization._lm_cost_functions import Residuals

_CPP: dict[str, Any] = reference_reader.load("v143/math/optimization")
_MINIMIZE: list[dict[str, Any]] = reference_reader.load("v143/math/levenbergmarquardt")["minimize"]

_CONSTRAINTS: dict[str, Constraint] = {
    "none": NoConstraint(),
    "positive": PositiveConstraint(),
    "boundary": BoundaryConstraint(0.5, 2.0),
}


@pytest.mark.parametrize("case", _MINIMIZE, ids=lambda c: c["name"])
def test_minimize(case: dict[str, Any]) -> None:
    f = Residuals(case["function"], case["jacobian"] == "analytic")
    problem = Problem(f, _CONSTRAINTS[case["constraint"]], np.array(case["start"], dtype=np.float64))
    end_criteria = EndCriteria(case["max_iterations"], 2, 1e-10, case["function_epsilon"], 1e-10)
    lm = LevenbergMarquardt(case["epsfcn"], case["xtol"], case["gtol"], case["jacobian"] != "none")
    if "error" in case:
        with pytest.raises(LibraryException) as error:
            lm.minimize(problem, end_criteria)
        assert str(error.value) == case["error"]
    else:
        assert int(lm.minimize(problem, end_criteria)) == case["type"]
        assert problem.current_value.tolist() == case["x"]
        tolerance.tight(problem.function_value, float(case["value"]))
    assert problem.function_evaluation == case["evaluations"]
    assert (f.value_calls, f.jacobian_calls) == (case["value_calls"], case["jacobian_calls"])


_CASES: dict[
    str,
    tuple[type[CostFunction], type[Constraint], list[float], bool, tuple[int, int, float, float, float]],
] = {
    "lm_rosenres": (
        RosenbrockResiduals,
        NoConstraint,
        [-1.2, 1.0],
        False,
        (2000, 100, 1e-12, 1e-12, 1e-12),
    ),
    "lm_rosenres_default": (
        RosenbrockResiduals,
        NoConstraint,
        [0.5, 0.5],
        False,
        (2000, 100, 1e-12, 1e-12, 1e-12),
    ),
    "lm_expfit": (
        ExpFitResiduals,
        NoConstraint,
        [1.0, -1.0],
        False,
        (2000, 100, 1e-12, 1e-12, 1e-12),
    ),
    "lm_expfit_costjac": (
        ExpFitResiduals,
        NoConstraint,
        [1.0, -1.0],
        True,
        (2000, 100, 1e-12, 1e-12, 1e-12),
    ),
    "lm_expfit_positive": (
        ExpFitResiduals,
        PositiveConstraint,
        [1.0, 0.5],
        False,
        (2000, 100, 1e-12, 1e-12, 1e-12),
    ),
    "lm_expfit_maxiter": (
        ExpFitResiduals,
        NoConstraint,
        [1.0, -1.0],
        False,
        (3, 2, 1e-12, 1e-12, 1e-12),
    ),
    "lm_expfit_loose_ftol": (
        ExpFitResiduals,
        NoConstraint,
        [1.0, -1.0],
        False,
        (2000, 100, 1e-12, 1e-3, 1e-12),
    ),
}


def _arr(values: list[float]) -> npt.NDArray[np.float64]:
    return np.array(values, dtype=np.float64)


def test_every_case_of_the_reference_is_run() -> None:
    assert set(_CASES) == set(_CPP["block_d_cases"])


@pytest.mark.parametrize("name", sorted(_CASES))
def test_fits(name: str) -> None:
    make_cost, make_constraint, x0, own_jacobian, ec_args = _CASES[name]
    problem = Problem(make_cost(), make_constraint(), _arr(x0))
    lm = LevenbergMarquardt(1e-8, 1e-8, 1e-8, own_jacobian)
    ec_type = lm.minimize(problem, EndCriteria(*ec_args))
    # LOOSE: this reference comes from a build with fused multiply-add, and the
    # finite differences amplify the last digit it changes (1.6e-10 in one case)
    for got, expected in zip(problem.current_value, _CPP[f"{name}_x"], strict=True):
        tolerance.loose(float(got), float(expected))
    tolerance.loose(problem.function_value, float(_CPP[f"{name}_f"]))
    assert int(ec_type) == _CPP[f"{name}_ec"]
    assert problem.function_evaluation == _CPP[f"{name}_nfev"]
    # Levenberg-Marquardt never computes a gradient
    assert problem.gradient_evaluation == _CPP[f"{name}_ngev"] == 0
    assert problem.gradient_norm_value == NULL_REAL


@pytest.mark.parametrize("index", range(len(_CPP["lm_traj_k"])))
def test_iterates(index: int) -> None:
    """The exponential fit stopped after 3, 4, ... iterations."""
    problem = Problem(ExpFitResiduals(), NoConstraint(), _arr([1.0, -1.0]))
    end_criteria = EndCriteria(_CPP["lm_traj_k"][index], 2, 1e-12, 1e-12, 1e-12)
    ec_type = LevenbergMarquardt(1e-8, 1e-8, 1e-8).minimize(problem, end_criteria)
    n = _CPP["lm_traj_n"]
    expected_x = _CPP["lm_traj_x"][n * index : n * (index + 1)]
    for got, expected in zip(problem.current_value, expected_x, strict=True):
        tolerance.tight(float(got), float(expected))
    tolerance.tight(problem.function_value, float(_CPP["lm_traj_f"][index]))
    assert int(ec_type) == _CPP["lm_traj_ec"][index]
    assert problem.function_evaluation == _CPP["lm_traj_nfev"][index]


def test_cost_function_may_change_its_argument() -> None:
    """Each evaluation gets its own copy of the point, as in C++."""

    class Careless(RosenbrockResiduals):
        def values(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            result = super().values(x)
            x[:] = 0.0
            return result

    problem = Problem(Careless(), NoConstraint(), _arr([-1.2, 1.0]))
    LevenbergMarquardt(1e-8, 1e-8, 1e-8).minimize(problem, EndCriteria(2000, 100, 1e-12, 1e-12, 1e-12))
    assert problem.function_evaluation == _CPP["lm_rosenres_nfev"]


def test_success_is_always_a_stationary_function_value() -> None:
    """C++ maps every way MINPACK can succeed to this one type."""
    types = {Type(case["type"]) for case in _MINIMIZE if "type" in case}
    assert types == {Type.StationaryFunctionValue, Type.MaxIterations, Type.FunctionEpsilon}
