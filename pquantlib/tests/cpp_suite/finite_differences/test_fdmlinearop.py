"""Layouts, meshers, derivative operators and solvers for finite differences, one by one and in the Heston model.

# C++ parity: test-suite/fdmlinearop.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import copy
from typing import Any, NamedTuple, cast

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from pquantlib.cashflows.dividend import FixedDividend
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import elementwise
from pquantlib.math.array import Array, dot_product
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.integrals.discrete_integrals import DiscreteSimpsonIntegral, DiscreteTrapezoidIntegral
from pquantlib.math.interpolations.bicubic_spline import BicubicSpline
from pquantlib.math.interpolations.bilinear import BilinearInterpolation
from pquantlib.math.interpolations.cubic_interpolation import MonotonicCubicNaturalSpline
from pquantlib.math.matrix import Matrix
from pquantlib.math.matrixutilities.bicgstab import BiCGstab
from pquantlib.math.matrixutilities.gmres import GMRES
from pquantlib.math.matrixutilities.sparse_ilu_preconditioner import SparseILUPreconditioner
from pquantlib.math.matrixutilities.sparse_matrix import prod
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.methods.finitedifferences.fdm_boundary_condition import BoundaryConditionSide
from pquantlib.methods.finitedifferences.meshers.concentrating_1d_mesher import Concentrating1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_black_scholes_mesher import FdmBlackScholesMesher
from pquantlib.methods.finitedifferences.meshers.fdm_heston_variance_mesher import FdmHestonVarianceMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.meshers.uniform_grid_mesher import UniformGridMesher
from pquantlib.methods.finitedifferences.operators.fdm_black_scholes_op import FdmBlackScholesOp
from pquantlib.methods.finitedifferences.operators.fdm_heston_hull_white_op import FdmHestonHullWhiteOp
from pquantlib.methods.finitedifferences.operators.fdm_heston_op import FdmHestonOp
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import FdmLinearOpLayout
from pquantlib.methods.finitedifferences.operators.first_derivative_op import FirstDerivativeOp
from pquantlib.methods.finitedifferences.operators.numerical_differentiation import NumericalDifferentiation
from pquantlib.methods.finitedifferences.operators.second_derivative_op import SecondDerivativeOp
from pquantlib.methods.finitedifferences.operators.second_order_mixed_derivative_op import (
    SecondOrderMixedDerivativeOp,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_3dim_solver import Fdm3DimSolver
from pquantlib.methods.finitedifferences.solvers.fdm_backward_solver import FdmBackwardSolver
from pquantlib.methods.finitedifferences.solvers.fdm_heston_solver import FdmHestonSolver
from pquantlib.methods.finitedifferences.solvers.fdm_ndim_solver import FdmNdimSolver
from pquantlib.methods.finitedifferences.solvers.fdm_solver_desc import FdmSolverDesc
from pquantlib.methods.finitedifferences.step_conditions.fdm_american_step_condition import (
    FdmAmericanStepCondition,
)
from pquantlib.methods.finitedifferences.step_conditions.fdm_step_condition_composite import (
    FdmStepConditionComposite,
)
from pquantlib.methods.finitedifferences.step_conditions.step_condition import StepCondition
from pquantlib.methods.finitedifferences.utilities.fdm_dirichlet_boundary import FdmDirichletBoundary
from pquantlib.methods.finitedifferences.utilities.fdm_dividend_handler import FdmDividendHandler
from pquantlib.methods.finitedifferences.utilities.fdm_inner_value_calculator import FdmLogInnerValue
from pquantlib.methods.finitedifferences.utilities.fdm_mesher_integral import FdmMesherIntegral
from pquantlib.payoffs import CashOrNothingPayoff, OptionType, Payoff, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.hull_white_forward_process import HullWhiteForwardProcess
from pquantlib.processes.hull_white_process import HullWhiteProcess
from pquantlib.processes.hybrid_heston_hull_white_process import HybridHestonHullWhiteProcess
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..exotic_options._tools import Checks, evaluation_date, set_evaluation_date
from ..utilities import flat_rate, flat_vol, time_to_days
from ._tools import bs_process, date, heston_process


class _ExpressCondition(StepCondition):
    """Pays the redemption at an exercise time where the spot is above the trigger level."""

    def __init__(
        self,
        redemptions: Sequence[float],
        trigger_levels: Sequence[float],
        exercise_times: Sequence[float],
        mesher: FdmMesher,
    ) -> None:
        self._redemptions, self._trigger_levels = redemptions, trigger_levels
        self._exercise_times = exercise_times
        self._spots = elementwise.exp(mesher.locations(0))

    def apply_to(self, a: Array, t: float) -> None:
        if t in self._exercise_times:
            index = self._exercise_times.index(t)
            a[self._spots > self._trigger_levels[index]] = self._redemptions[index]


class _ExpressPayoff(Payoff):
    def name(self) -> str:
        return "ExpressPayoff"

    def description(self) -> str:
        return "ExpressPayoff"

    def __call__(self, price: float) -> float:
        return (108.0 if price >= 100.0 else 100.0) - (100.0 - price if price <= 75.0 else 0.0)


def _heston_hull_white(maturity: float) -> HybridHestonHullWhiteProcess:
    dc = Actual365Fixed()
    today = evaluation_date()
    dates = [today + Period(i, TimeUnit.Years) for i in range(26)]
    risk_free_rate = InterpolatedZeroCurve(dates, [0.05] * 26, dc)
    dividend_yield = InterpolatedZeroCurve(dates, [0.02] * 26, dc)
    v0 = 0.04
    heston = heston_process(risk_free_rate, dividend_yield, 100.0, v0, 1.0, v0 * 0.75, 0.4, -0.7)
    hull_white = HullWhiteForwardProcess(risk_free_rate, 0.00883, 0.01)
    hull_white.set_forward_measure_time(maturity)
    return HybridHestonHullWhiteProcess(heston, hull_white, -0.7)


class _Problem(NamedTuple):
    mesher: FdmMesher
    process: HestonProcess
    op: FdmHestonOp


def _heston_problem(x_max: float) -> _Problem:
    """A year in the Heston model on 200 log spots up to ``x_max`` and 100 variances."""
    mesher = UniformGridMesher(FdmLinearOpLayout((200, 100)), [(3.8, x_max), (0.0, 1.0)])
    r_ts, q_ts = flat_rate(0.05, Actual365Fixed()), flat_rate(0.0, Actual365Fixed())
    process = heston_process(r_ts, q_ts, 100.0, 0.04, 2.5, 0.04, 0.66, -0.8)
    set_evaluation_date(date(28, Month.March, 2004))
    return _Problem(mesher, process, FdmHestonOp(mesher, process))


def _surface(mesher: FdmMesher, values: Array) -> BilinearInterpolation:
    """The values as a function of the variance and the log spot."""
    n_x, n_v = mesher.layout().dim()
    return BilinearInterpolation(
        mesher.locations(1)[::n_x], mesher.locations(0)[:n_x], values.reshape(n_v, n_x).T
    )


def _test_matrix(n: int, m: int, theta: float) -> Array:
    a = np.eye(n * m)
    for i in range(1, n - 1):
        for j in range(1, m - 1):
            im1, ip1, jm1, jp1 = i - 1, i + 1, j - 1, j + 1
            delta = theta / ((ip1 - im1) * (jp1 - jm1))
            k = i * m + j
            a[k, im1 * m + jm1] = delta
            a[k, im1 * m + jp1] = -delta
            a[k, ip1 * m + jm1] = -delta
            a[k, ip1 * m + jp1] = delta
    return a


def test_fdm_linear_op_layout() -> None:
    dim = (5, 7, 8)
    layout = FdmLinearOpLayout(dim)
    assert len(layout.dim()) == len(dim)
    assert layout.size() == math.prod(dim)

    for x in range(dim[0]):
        for y in range(dim[1]):
            for z in range(dim[2]):
                assert layout.index((x, y, z)) == x + y * dim[0] + z * dim[0] * dim[1]

    points = layout.iter()
    for z in range(dim[2]):
        for y in range(dim[1]):
            for x in range(dim[0]):
                point = next(points)
                for n in range(1, 4):
                    y_n = y + n if y < dim[1] - n else dim[1] - 1 - (y + n - (dim[1] - 1))
                    expected = x + z * dim[0] * dim[1] + y_n * dim[0]
                    assert layout.neighbourhood(point, 1, n) == expected, (x, y, z, n)
                for n in range(1, 7):
                    expected = x + y * dim[0] + abs(z - n) * dim[0] * dim[1]
                    assert layout.neighbourhood(point, 2, -n) == expected, (x, y, z, n)
    assert next(points, None) is None


def test_uniform_grid_mesher() -> None:
    dim = (5, 7, 8)
    layout = FdmLinearOpLayout(dim)
    mesher = UniformGridMesher(layout, [(-5, 10), (5, 100), (10, 20)])
    first = next(layout.iter())
    for direction, length in enumerate((15.0, 95.0, 10.0)):
        dx = length / (dim[direction] - 1)
        assert abs(dx - mesher.dminus(first, direction)) <= 100 * QL_EPSILON, direction
        assert abs(dx - mesher.dplus(first, direction)) <= 100 * QL_EPSILON, direction


def test_first_derivatives_map_apply() -> None:
    dim = (400, 100, 50)
    index = FdmLinearOpLayout(dim)
    boundaries = [(-5.0, 5.0), (0.0, 10.0), (5.0, 15.0)]
    mesher = UniformGridMesher(index, boundaries)
    r = elementwise.sin(mesher.locations(0)) + elementwise.cos(mesher.locations(2))
    t = FirstDerivativeOp(2, mesher).apply(r)

    start, end = boundaries[2]
    dz = (end - start) / (dim[2] - 1)
    # the derivative depends only on the third coordinate
    expected = np.array(
        [
            (math.cos(start + dz) - math.cos(start)) / dz,
            *(
                (math.cos(start + (z + 1) * dz) - math.cos(start + (z - 1) * dz)) / (2 * dz)
                for z in range(1, dim[2] - 1)
            ),
            (math.cos(end) - math.cos(end - dz)) / dz,
        ]
    )
    error = np.abs(t - expected[index.coordinates(2)])
    assert float(np.max(error)) <= 1e-10


def _waves(mesher: FdmMesher) -> tuple[Array, Array, Array, Array, Array]:
    """Sine and cosine of x and y, and the exponential of z."""
    x, y, z = (mesher.locations(direction) for direction in range(3))
    return elementwise.sin(x), elementwise.cos(x), elementwise.sin(y), elementwise.cos(y), elementwise.exp(z)


def test_second_derivatives_map_apply() -> None:
    dim = (50, 50, 50)
    index = FdmLinearOpLayout(dim)
    mesher = UniformGridMesher(index, [(0.0, 0.5)] * 3)
    sin_x, _, _, cos_y, exp_z = _waves(mesher)
    r = sin_x * cos_y * exp_z
    checks = Checks()
    for direction, sign in enumerate((-1.0, -1.0, 1.0)):
        t = SecondDerivativeOp(direction, mesher).apply(r)
        d = sign * r
        coordinates = index.coordinates(direction)
        d[(coordinates == 0) | (coordinates == dim[direction] - 1)] = 0.0
        checks.error(float(np.max(np.abs(d - t))), 5e-2, "second derivative in direction", direction)
    checks.done()


def test_derivative_weights_on_non_uniform_grids() -> None:
    meshers = FdmMesherComposite(
        Concentrating1dMesher(-2.0, 3.0, 50, (0.5, 0.01)),
        Concentrating1dMesher(0.5, 5.0, 25, (0.5, 0.1)),
        Concentrating1dMesher(-1.0, 2.0, 31, (1.5, 0.01)),
    )
    layout = meshers.layout()
    index = np.arange(layout.size())
    tol = 1e-13
    checks = Checks()

    for direction in range(3):
        first = cast("Any", FirstDerivativeOp(direction, meshers).to_matrix())
        second = cast("Any", SecondDerivativeOp(direction, meshers).to_matrix())
        grid_points = meshers.locations(direction)
        coordinates = layout.coordinates(direction)
        last = layout.dim()[direction] - 1

        for c in range(last + 1):
            rows = index[coordinates == c]
            # the columns of the weights: this point and its neighbours, without those beyond the boundary
            columns = [
                layout.neighbours((direction, offset))[rows]
                for offset in (-1, 0, 1)
                if 0 <= c + offset <= last
            ]
            distances = [grid_points[column] - grid_points[rows] for column in columns]
            # the grid is the same for all rows, so their weights are too
            assert all(float(np.ptp(distance)) == 0.0 for distance in distances)
            x_offsets = np.array([distance[0] for distance in distances])

            for order, matrix in ((1, first), (2, second)):
                weights = [np.asarray(matrix[rows, column], dtype=np.float64).ravel() for column in columns]
                if order == 2 and c in (0, last):
                    # free boundary condition by default
                    for weight in weights:
                        checks.error(float(np.max(np.abs(weight))), QL_EPSILON, "boundary", direction, c)
                    continue
                expected = NumericalDifferentiation(None, order, x_offsets).weights()
                for i, weight in enumerate(weights):
                    with np.errstate(all="ignore"):
                        error = float(np.max(np.abs((weight - float(expected[i])) / weight)))
                    checks.error(error, tol, "order", order, "direction", direction, "row", c, "weight", i)
    checks.done()


def test_second_order_mixed_derivatives_map_apply() -> None:
    mesher = UniformGridMesher(FdmLinearOpLayout((50, 50, 50)), [(0.0, 0.5)] * 3)
    sin_x, cos_x, sin_y, cos_y, exp_z = _waves(mesher)
    r = sin_x * cos_y * exp_z
    checks = Checks()
    for d0, d1, expected in (
        (0, 1, -cos_x * sin_y * exp_z),
        (0, 2, cos_x * cos_y * exp_z),
        (1, 2, -sin_x * sin_y * exp_z),
    ):
        t = SecondOrderMixedDerivativeOp(d0, d1, mesher).apply(r)
        u = SecondOrderMixedDerivativeOp(d1, d0, mesher).apply(r)
        checks.error(float(np.max(np.abs(expected - t))), 5e-2, "derivative", d0, d1)
        checks.error(float(np.max(np.abs(t - u))), 1e5 * QL_EPSILON, "order of the directions", d0, d1)
    checks.done()


def test_triple_band_map_solve() -> None:
    layout = FdmLinearOpLayout((100, 400))
    mesher = UniformGridMesher(layout, [(0.0, 1.0), (0.0, 1.0)])
    i = np.arange(layout.size(), dtype=np.float64)
    u = elementwise.sin(0.1 * i) + elementwise.cos(0.35 * i)
    checks = Checks()

    dy = FirstDerivativeOp(1, mesher)
    dy.axpyb(np.array([2.0]), dy, dy, np.array([1.0]))
    copy_of_dy = copy(dy)
    t = dy.solve_splitting(copy_of_dy.apply(u), 1.0, 0.0)
    checks.error(float(np.max(np.abs(u - t))), 1e-6, "dy")

    dx = FirstDerivativeOp(0, mesher)
    dx.axpyb(None, dx, dx, np.array([1.0]))
    copy_of_dx = copy(dx)
    t = dx.solve_splitting(copy_of_dx.apply(u), 1.0, 0.0)
    checks.error(float(np.max(np.abs(u - t))), 1e-6, "dx")

    dxx = SecondDerivativeOp(0, mesher)
    dxx.axpyb(np.array([0.5]), dxx, dx, np.array([1.0]))
    copy_of_dxx = copy(dxx)
    t = dxx.solve_splitting(copy_of_dxx.apply(u), 1.0, 0.0)
    checks.error(float(np.max(np.abs(u - t))), 1e-6, "dxx")

    # a sum is a new operator
    copy_of_dxx.add(SecondDerivativeOp(1, mesher))
    t = dxx.solve_splitting(copy_of_dxx.apply(u), 1.0, 0.0)
    checks.error(float(np.max(np.abs(u - t))), 1e-6, "dxx after a sum")
    checks.done()


def test_fdm_heston_barrier() -> None:
    mesher, _, op = _heston_problem(4.905274778)
    rhs = np.maximum(elementwise.exp(mesher.locations(0)) - 100, 0.0)
    boundary = FdmDirichletBoundary(mesher, 0.0, 0, BoundaryConditionSide.UPPER)
    solver = FdmBackwardSolver(op, None, FdmSchemeDesc.hundsdorfer(), [boundary])
    surface = _surface(mesher, solver.rollback(rhs, 1.0, 0.0, 50, 0))

    x, v0 = 100.0, 0.04
    npv = surface(v0, math.log(x))
    up, down = surface(v0, math.log(x + 1)), surface(v0, math.log(x - 1))
    checks = Checks()
    checks.close(npv, 9.049016, 0.000001, "value")
    checks.close(0.5 * (up - down), 0.511285, 0.000001, "delta")
    checks.close(up + down - 2 * npv, -0.034296, 0.000001, "gamma")
    checks.done()


def test_fdm_heston_american() -> None:
    mesher, _, op = _heston_problem(math.log(220.0))
    payoff = PlainVanillaPayoff(OptionType.Put, 100.0)
    rhs = np.array([payoff(s) for s in elementwise.exp(mesher.locations(0)).tolist()])
    condition = FdmAmericanStepCondition(mesher, FdmLogInnerValue(payoff, mesher, 0))
    solver = FdmBackwardSolver(op, FdmStepConditionComposite([], [condition]), FdmSchemeDesc.hundsdorfer())
    npv = _surface(mesher, solver.rollback(rhs, 1.0, 0.0, 50, 0))(0.04, math.log(100.0))
    assert abs(npv - 5.641648) <= 0.000001, npv


def test_fdm_heston_express() -> None:
    mesher, process, _ = _heston_problem(math.log(220.0))
    exercise_times = [0.333, 0.666]
    r_ts = process.risk_free_rate()
    dividend = FixedDividend(2.5, evaluation_date() + Period(6, TimeUnit.Months))
    dividend_condition = FdmDividendHandler([dividend], mesher, r_ts.reference_date(), r_ts.day_counter(), 0)
    express_condition = _ExpressCondition([108.0, 108.0], [100.0, 100.0], exercise_times, mesher)
    condition = FdmStepConditionComposite(
        [exercise_times, dividend_condition.dividend_times()], [express_condition, dividend_condition]
    )
    calculator = FdmLogInnerValue(_ExpressPayoff(), mesher, 0)
    solver = FdmHestonSolver(
        process, FdmSolverDesc(mesher, condition, calculator.avg_inner_value, 1.0, 50, 0)
    )

    s, v0 = process.s0().value(), 0.04
    checks = Checks()
    checks.close(solver.value_at(s, v0), 101.027, 0.01, "value")
    checks.close(solver.delta_at(s, v0), 0.4181, 0.001, "delta")
    checks.close(solver.gamma_at(s, v0), -0.0400, 0.001, "gamma")
    checks.close(solver.mean_variance_delta_at(s, v0), 0.6602, 0.001, "mean variance delta")
    checks.close(solver.mean_variance_gamma_at(s, v0), -0.0316, 0.001, "mean variance gamma")
    checks.done()


def test_fdm_heston_hull_white_op() -> None:
    today = date(28, Month.March, 2004)
    set_evaluation_date(today)
    maturity = Actual365Fixed().year_fraction(today, date(28, Month.March, 2012))
    joint_process = _heston_hull_white(maturity)
    heston, hull_white_forward = joint_process.heston_process(), joint_process.hull_white_process()

    dim = (51, 31, 31)
    mesher = FdmMesherComposite(
        Uniform1dMesher(math.log(22.0), math.log(440.0), dim[0]),
        FdmHestonVarianceMesher(dim[1], heston, maturity),
        Uniform1dMesher(-0.15, 0.15, dim[2]),
    )
    calculator = FdmLogInnerValue(PlainVanillaPayoff(OptionType.Call, 160.0), mesher, 0)
    desc = FdmSolverDesc(
        mesher, FdmStepConditionComposite([], []), calculator.avg_inner_value, maturity, 100, 0
    )
    hull_white = HullWhiteProcess(heston.risk_free_rate(), hull_white_forward.a(), hull_white_forward.sigma())
    op = FdmHestonHullWhiteOp(mesher, heston, hull_white, joint_process.eta())

    rhs = np.array([calculator.avg_inner_value(point, maturity) for point in mesher.layout().iter()])
    rhs = FdmBackwardSolver(op, None, FdmSchemeDesc.hundsdorfer()).rollback(rhs, maturity, 0.0, 100, 0)

    tx, ty, tr = (m.locations() for m in mesher.get_fdm_1d_meshers())
    x0, v0, r0 = math.log(100.0), heston.v0, 0.0
    y = [BicubicSpline(ty, tx, slice_.T)(v0, x0) for slice_ in rhs.reshape(dim[::-1])]
    direct = MonotonicCubicNaturalSpline(tr, np.array(y))(r0)

    solver_3d = Fdm3DimSolver(desc, FdmSchemeDesc.hundsdorfer(), op)
    solver_nd = FdmNdimSolver(desc, FdmSchemeDesc.hundsdorfer(), op, 3)
    value_3d, theta_3d = solver_3d.interpolate_at(x0, v0, r0), solver_3d.theta_at(x0, v0, r0)
    x = [x0, v0, r0]
    checks = Checks()
    checks.close(direct, value_3d, 1e-4, "three dimensions")
    checks.close(solver_nd.interpolate_at(x), value_3d, 1e-4, "n dimensions")
    checks.close(solver_nd.theta_at(x), theta_3d, 1e-4, "theta in n dimensions")
    # C++ has the value of MCHestonHullWhiteEngine for 200 steps, antithetic and control variate, seed 42
    # and this tolerance as a constant, because the engine takes far too long.
    tol = 0.025
    checks.close(direct, 4.73, 3 * tol, "Monte Carlo")
    checks.done()


class _LinearSystem:
    """A sparse matrix with a preconditioner, and a right-hand side of random numbers."""

    def __init__(self) -> None:
        n, m = 41, 21
        self.size = n * m
        a = _test_matrix(n, m, 1.0)
        self._a = csr_matrix(a)
        self.preconditioner = SparseILUPreconditioner(a, 4).apply
        self.b = MersenneTwisterUniformRng(1234).next_reals(self.size)

    def product(self, x: Array) -> Array:
        return prod(self._a, x)

    def error(self, x: Array) -> float:
        difference = self.b - self.product(x)
        return math.sqrt(dot_product(difference, difference) / dot_product(self.b, self.b))


def test_bi_cgstab() -> None:
    system = _LinearSystem()
    tol = 1e-10
    x = BiCGstab(system.product, system.size, tol, system.preconditioner).solve(system.b).x
    assert system.error(x) <= tol


def test_gmres() -> None:
    system = _LinearSystem()
    tol = 1e-10
    result = GMRES(system.product, system.size, tol, system.preconditioner).solve(system.b, system.b)
    error = system.error(result.x)
    assert error <= tol
    assert abs(error - result.errors[-1]) <= 10 * QL_EPSILON, (error, result.errors[-1])

    restarted = GMRES(system.product, 5, tol, system.preconditioner)
    assert restarted.solve_with_restart(5, system.b, system.b).errors[-1] <= tol


def test_crank_nicolson_with_damping() -> None:
    """A digital option, whose payoff jumps, needs the implicit steps in front."""
    dc = Actual360()
    today = evaluation_date()
    spot = 100.0
    process = bs_process(
        spot, flat_rate(0.06, dc, today), flat_rate(0.06, dc, today), flat_vol(0.35, dc, today)
    )
    payoff = CashOrNothingPayoff(OptionType.Put, 100, 10.0)
    maturity = 0.75
    option = VanillaOption(payoff, EuropeanExercise(today + time_to_days(maturity)))
    option.set_pricing_engine(AnalyticEuropeanEngine(process))
    expected_value, expected_gamma = option.npv(), option.gamma()

    cs_steps, damping_steps, x_grid = 25, 3, 400
    mesher = FdmMesherComposite(
        FdmBlackScholesMesher(
            x_grid, process, maturity, payoff.strike(), None, None, 0.0001, 1.5, (payoff.strike(), 0.01)
        )
    )
    op = FdmBlackScholesOp(mesher, process, payoff.strike())
    calculator = FdmLogInnerValue(payoff, mesher, 0)
    rhs = np.array([calculator.avg_inner_value(point, maturity) for point in mesher.layout().iter()])
    solver = FdmBackwardSolver(op, None, FdmSchemeDesc.douglas())
    rhs = solver.rollback(rhs, maturity, 0.0, cs_steps, damping_steps)

    spline = MonotonicCubicNaturalSpline(mesher.locations(0), rhs)
    x = math.log(spot)
    value = spline(x)
    gamma = (spline.second_derivative(x) - spline.derivative(x)) / (spot * spot)
    rel_tol = 2e-3
    checks = Checks()
    checks.close(value, expected_value, rel_tol * expected_value, "value")
    checks.close(gamma, expected_gamma, rel_tol * expected_gamma, "gamma")
    checks.done()


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
def test_spare_matrix_reference() -> None:
    """C++ has a type for references to sparse matrices; here every name is one."""
    rows, columns, n_matrices, n_elements = 10, 10, 5, 50
    rng = MersenneTwisterUniformRng(1234)
    expected = cast("Any", csr_matrix((rows, columns)))
    matrices = [cast("Any", csr_matrix((rows, columns))) for _ in range(n_matrices)]
    references: list[Any] = []
    for matrix in matrices:
        reference = matrix
        for _ in range(n_elements):
            row, column = int(rng.next_real() * rows), int(rng.next_real() * columns)
            value = rng.next_real()
            reference[row, column] += value
            expected[row, column] += value
        references.append(reference)

    calculated = references[0].copy()
    for reference in references[1:]:
        calculated = calculated + reference
    difference: Matrix = calculated.toarray() - expected.toarray()
    assert float(np.max(np.abs(difference))) <= 100 * QL_EPSILON
    assert all(matrix.nnz > 0 for matrix in matrices)


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
def test_sparse_matrix_zero_assignment() -> None:
    """A zero that was assigned is an element like any other."""
    m = cast("Any", csr_matrix((5, 5)))
    assert m.nnz == 0
    m[0, 0] = 0.0
    m[1, 2] = 0.0
    assert m.nnz == 2
    m[1, 3] = 1.0
    assert m.nnz == 3
    m[1, 3] = 0.0
    assert m.nnz == 3


def test_fdm_mesher_integral() -> None:
    mesher = FdmMesherComposite(
        Concentrating1dMesher(-1, 1.6, 21, (0, 0.1)),
        Concentrating1dMesher(-3, 4, 11, (1, 0.01)),
        Concentrating1dMesher(-2, 1, 5, (0.5, 0.1)),
    )
    x, y, z = (mesher.locations(direction) for direction in range(3))
    f = x * x + 3 * y * y - 3 * z * z + 2 * x * y - x * z - 3 * y * z + 4 * x - y - 3 * z + 2
    tol = 1e-12
    checks = Checks()
    # Simpson's rule is exact for a polynomial of the second degree.
    simpson = FdmMesherIntegral(mesher, DiscreteSimpsonIntegral()).integrate(f)
    checks.close(simpson, 876.512, tol * 876.512, "Simpson")
    trapezoid = FdmMesherIntegral(mesher, DiscreteTrapezoidIntegral()).integrate(f)
    checks.close(trapezoid, 917.0148209153263, tol * 917.0148209153263, "trapezoid")
    checks.done()


def test_high_interest_rate_black_scholes_mesher() -> None:
    dc = Actual365Fixed()
    today = date(11, Month.February, 2018)
    spot, r, q, v = 100.0, 0.21, 0.02, 0.25
    process = bs_process(spot, flat_rate(q, dc, today), flat_rate(r, dc, today), flat_vol(v, dc, today))
    size, maturity, strike = 10, 2.0, 100.0
    eps, norm_inv_eps, scale_factor = 0.05, 1.64485363, 2.5
    loc = FdmBlackScholesMesher(size, process, maturity, strike, None, None, eps, scale_factor).locations()

    width = math.exp(norm_inv_eps * scale_factor * v * math.sqrt(maturity))
    minimum = spot / width
    maximum = (
        spot
        / process.risk_free_rate().discount(maturity)
        * process.dividend_yield().discount(maturity)
        * width
    )
    rel_tol = 1e-7
    checks = Checks()
    checks.close(math.exp(loc[-1]), maximum, rel_tol * maximum, "upper bound")
    checks.close(math.exp(loc[0]), minimum, rel_tol * minimum, "lower bound")
    checks.done()


def test_low_volatility_high_discrete_dividend_black_scholes_mesher() -> None:
    dc = Actual365Fixed()
    today = date(28, Month.January, 2018)
    spot = 100.0
    q_ts, r_ts = flat_rate(0.07, dc, today), flat_rate(0.16, dc, today)
    process = bs_process(spot, q_ts, r_ts, flat_vol(0.0, dc, today))
    first_date, first_amount = today + Period(7, TimeUnit.Months), 10.0
    second_date, second_amount = today + Period(11, TimeUnit.Months), 5.0
    dividends = [FixedDividend(first_amount, first_date), FixedDividend(second_amount, second_date)]
    size, maturity, strike, eps, scale_factor = 5, 1.0, 100.0, 0.0001, 1.5
    loc = FdmBlackScholesMesher(
        size, process, maturity, strike, None, None, eps, scale_factor, (None, None), dividends
    ).locations()

    maximum = spot * q_ts.discount(first_date) / r_ts.discount(first_date)
    minimum = (1 - first_amount / maximum) * spot * q_ts.discount(second_date) / r_ts.discount(
        second_date
    ) - second_amount
    rel_tol = 1e5 * QL_EPSILON
    checks = Checks()
    checks.close(math.exp(loc[-1]), maximum, rel_tol * maximum, "upper bound")
    checks.close(math.exp(loc[0]), minimum, rel_tol * minimum, "lower bound")
    checks.done()
