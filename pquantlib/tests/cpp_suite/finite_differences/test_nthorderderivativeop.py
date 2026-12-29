"""Derivative operators of any order on any number of points: weights, and convergence in the Heston model.

# C++ parity: test-suite/nthorderderivativeop.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, cast

import numpy as np
from scipy.sparse import (  # pyright: ignore[reportMissingTypeStubs]
    csr_matrix,  # pyright: ignore[reportUnknownVariableType]
    diags_array,  # pyright: ignore[reportUnknownVariableType]
    eye_array,  # pyright: ignore[reportUnknownVariableType]
)

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import elementwise
from pquantlib.math.array import Array, dot_product
from pquantlib.math.closeness import close_enough
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.math.interpolations.bicubic_spline import BicubicSpline
from pquantlib.math.matrix import Matrix
from pquantlib.math.matrixutilities.sparse_matrix import prod
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.richardson_extrapolation import RichardsonExtrapolation
from pquantlib.methods.finitedifferences.meshers.concentrating_1d_mesher import Concentrating1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_1d_mesher import Fdm1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_heston_variance_mesher import FdmHestonVarianceMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher import FdmMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.predefined_1d_mesher import Predefined1dMesher
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op import FdmLinearOp
from pquantlib.methods.finitedifferences.operators.first_derivative_op import FirstDerivativeOp
from pquantlib.methods.finitedifferences.operators.nth_order_derivative_op import NthOrderDerivativeOp
from pquantlib.methods.finitedifferences.operators.second_derivative_op import SecondDerivativeOp
from pquantlib.methods.finitedifferences.operators.second_order_mixed_derivative_op import (
    SecondOrderMixedDerivativeOp,
)
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_backward_solver import FdmBackwardSolver
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..exotic_options._tools import Checks
from ..utilities import flat_rate
from ._tools import date, heston_process


def _sparse(op: FdmLinearOp) -> Any:
    return cast("Any", op.to_matrix())


def _dense(op: FdmLinearOp) -> Array:
    return _sparse(op).toarray()


def _check_rows(op: FdmLinearOp, unit: float, expected: Mapping[int, Sequence[float | None]]) -> None:
    """Rows of the matrix in the given unit. ``None`` stands for a zero that is only almost one."""
    matrix = _dense(op)
    checks = Checks()
    for i, row in expected.items():
        assert len(row) == matrix.shape[1]
        for j, weight in enumerate(row):
            value = float(matrix[i, j])
            if weight is None:
                checks.error(abs(value), 42 * QL_EPSILON, "row", i, "column", j)
            else:
                checks.that(close_enough(value, weight * unit), "row", i, "column", j, value, weight * unit)
    checks.done()


def test_sparse_matrix_apply() -> None:
    sm = cast("Any", csr_matrix(([3.0], ([1], [3])), shape=(5, 7)))
    assert sm.shape == (5, 7)
    y = prod(sm, np.arange(7.0))
    for i, expected in enumerate((0.0, 3.0 * 3.0, 0.0, 0.0, 0.0)):
        assert close_enough(float(y[i]), expected), i


def test_first_order_2_points_apply() -> None:
    dx = 1 / 5.0
    op = NthOrderDerivativeOp(0, 1, 3, FdmMesherComposite(Uniform1dMesher(0.0, 1.0, 6)))
    y = op.apply(np.arange(6.0))
    assert y.size == 6
    assert all(close_enough(v, 1 / dx) for v in y.tolist()), y


def test_first_order_3_points_on_uniform_grid() -> None:
    op = NthOrderDerivativeOp(0, 1, 3, FdmMesherComposite(Uniform1dMesher(0.0, 1.0, 6)))
    expected = {
        2: (0.0, -0.5, None, 0.5, 0.0, 0.0),
        0: (-3.0 / 2.0, 2.0, -0.5, 0.0, 0.0, 0.0),
        5: (0.0, 0.0, 0.0, 0.5, -2.0, 3.0 / 2.0),
    }
    _check_rows(op, 1.0 / 0.2, expected)


def test_first_order_5_points_on_uniform_grid() -> None:
    op = NthOrderDerivativeOp(0, 1, 5, FdmMesherComposite(Uniform1dMesher(0.0, 2.0, 6)))
    expected = {
        2: (1.0 / 12.0, -2.0 / 3.0, None, 2.0 / 3.0, -1.0 / 12.0, 0.0),
        0: (-25.0 / 12.0, 4.0, -3.0, 4.0 / 3.0, -0.25, 0.0),
        1: (-0.25, -5.0 / 6.0, 3.0 / 2.0, -0.5, 1.0 / 12.0, 0.0),
        4: (0.0, -1.0 / 12.0, 0.5, -3.0 / 2.0, 5.0 / 6.0, 0.25),
        5: (0.0, 0.25, -4.0 / 3.0, 3.0, -4.0, 25.0 / 12.0),
    }
    _check_rows(op, 1.0 / 0.4, expected)


def test_first_order_2_points_on_uniform_grid() -> None:
    op = NthOrderDerivativeOp(0, 1, 2, FdmMesherComposite(Uniform1dMesher(0.0, 0.6, 4)))
    expected = {
        0: (-1.0, 1.0, 0.0, 0.0),
        1: (-1.0, 1.0, 0.0, 0.0),
        2: (0.0, -1.0, 1.0, 0.0),
        3: (0.0, 0.0, -1.0, 1.0),
    }
    _check_rows(op, 1.0 / 0.2, expected)


def test_first_order_4_points_on_uniform_grid() -> None:
    op = NthOrderDerivativeOp(0, 1, 4, FdmMesherComposite(Uniform1dMesher(0.0, 0.6, 4)))
    expected = {
        0: (-11.0 / 6.0, 3.0, -1.5, 1.0 / 3.0),
        1: (-1.0 / 3.0, -0.5, 1.0, -1.0 / 6.0),
        2: (1.0 / 6.0, -1.0, 0.5, 1.0 / 3.0),
        3: (-1.0 / 3.0, 1.5, -3.0, 11.0 / 6.0),
    }
    _check_rows(op, 1.0 / 0.2, expected)


def test_first_order_2_points_on_2_dim_uniform_grid() -> None:
    ddx = 1.0 / 0.2
    x_grid = 4
    mesher = FdmMesherComposite(Uniform1dMesher(0.0, 1, x_grid), Uniform1dMesher(0.0, 0.4, 3))
    m = _dense(NthOrderDerivativeOp(1, 1, 2, mesher))
    # the columns of the three points of the second direction, by the coordinate of the row
    weights = {0: (-ddx, ddx, 0.0), 1: (-ddx, ddx, 0.0), 2: (0.0, -ddx, ddx)}
    for point in mesher.layout().iter():
        i, iy = point.index, point.coordinates[1]
        for column, expected in enumerate(weights[iy]):
            value = float(m[i, i + (column - iy) * x_grid])
            assert close_enough(value, expected), (i, column, value)


def test_second_order_3_points_non_uniform_grid() -> None:
    op = NthOrderDerivativeOp(0, 2, 3, FdmMesherComposite(Predefined1dMesher([0.5, 1.0, 2.0, 4.0])))
    expected = {
        0: (8.0 / 3.0, -4.0, 4.0 / 3.0, 0.0),
        1: (8.0 / 3.0, -4.0, 4.0 / 3.0, 0.0),
        2: (0.0, 2.0 / 3.0, -1.0, 1.0 / 3.0),
        3: (0.0, 2.0 / 3.0, -1.0, 1.0 / 3.0),
    }
    _check_rows(op, 1.0, expected)


def test_second_order_4_points_non_uniform_grid() -> None:
    op = NthOrderDerivativeOp(0, 2, 4, FdmMesherComposite(Predefined1dMesher([0.5, 1.0, 2.0, 4.0, 8.0])))
    expected = {
        0: (88.0 / 21.0, -140.0 / 21.0, 56.0 / 21.0, -4.0 / 21.0, 0.0),
        1: (64.0 / 21.0, -98.0 / 21.0, 35.0 / 21.0, -1.0 / 21.0, 0.0),
        2: (16.0 / 21.0, -2.0 / 3.0, -1.0 / 3.0, 5.0 / 21.0, 0.0),
        3: (0.0, 4.0 / 21.0, -1.0 / 6.0, -1.0 / 12.0, 5.0 / 84.0),
        4: (0.0, -20.0 / 21.0, 11.0 / 6.0, -13.0 / 12.0, 17.0 / 84.0),
    }
    _check_rows(op, 1.0, expected)


def test_third_order_4_points_uniform_grid() -> None:
    op = NthOrderDerivativeOp(0, 3, 4, FdmMesherComposite(Uniform1dMesher(0.0, 0.6, 4)))
    _check_rows(op, 1.0, dict.fromkeys(range(4), (-125.0, 375.0, -375.0, 125.0)))


class _GridSetup(NamedTuple):
    alpha: float
    density: float
    cell_avg: bool
    mid_point: bool
    n_points: int
    t_grid: int
    y_grid: int
    v_grid: int
    scheme: FdmSchemeDesc


class _HestonNthOrderOp:
    """The Heston operator with derivatives on ``n_points`` points and without splitting."""

    def __init__(self, n_points: int, process: HestonProcess, mesher: FdmMesher) -> None:
        kappa, theta, sigma, rho = process.kappa, process.theta, process.sigma, process.rho
        size = mesher.layout().size()
        self._preconditioner = SecondDerivativeOp(0, mesher).mult(np.full(size, 0.5 * theta))

        vv = mesher.locations(1)
        variance_values = 0.5 * vv
        coordinates = mesher.layout().coordinates(0)
        variance_values[(coordinates == 0) | (coordinates == mesher.layout().dim()[0] - 1)] = 0.0

        diagonal = cast("Any", diags_array)
        v, u, r_v = diagonal(variance_values), diagonal(vv), diagonal(variance_values - 0.5 * theta)
        dx, dxx = (_sparse(NthOrderDerivativeOp(0, order, n_points, mesher)) for order in (1, 2))
        dv, dvv = (_sparse(NthOrderDerivativeOp(1, order, n_points, mesher)) for order in (1, 2))
        self._map: csr_matrix = cast("Any", csr_matrix)(
            -r_v @ dx
            + v @ dxx
            + (0.5 * rho * sigma) * (u @ (dx @ dv + dv @ dx))
            + (0.5 * sigma * sigma) * (u @ dvv)
            + kappa * ((theta * cast("Any", eye_array)(size) - u) @ dv)
        )

    def size(self) -> int:
        return 2

    def set_time(self, t1: float, t2: float) -> None:
        pass

    def apply(self, r: Array) -> Array:
        return prod(self._map, r)

    def apply_mixed(self, r: Array) -> Array:
        qassert.fail("operator splitting is not supported")

    def apply_direction(self, direction: int, r: Array) -> Array:
        qassert.fail("operator splitting is not supported")

    def solve_splitting(self, direction: int, r: Array, dt: float) -> Array:
        qassert.fail("operator splitting is not supported")

    def preconditioner(self, r: Array, dt: float) -> Array:
        return self._preconditioner.solve_splitting(r, dt, 1.0)


def _price_report(setup: _GridSetup, strikes: Array) -> Array:
    """The differences between the analytic prices of puts and those on the grid."""
    dc = Actual365Fixed()
    today = date(2, Month.May, 2018)
    maturity = today + Period(1, TimeUnit.Years)
    t = dc.year_fraction(today, maturity)
    r_ts, q_ts = flat_rate(0.05, dc, today), flat_rate(0.0, dc, today)

    s, vol = 100.0, 0.2
    process = heston_process(r_ts, q_ts, s, vol * vol, 1.0, vol * vol, 0.2, -0.75)
    std_dev = vol * math.sqrt(t)
    df = q_ts.discount(maturity) / r_ts.discount(maturity)
    y = math.log(s)
    y_min, y_max = y - setup.alpha * std_dev, y + setup.alpha * std_dev
    vol2 = 0.5 * vol * vol * t

    diffs: list[float] = []
    for strike in strikes.tolist():
        special_point = math.log(strike / df) + vol2
        loc = Concentrating1dMesher(y_min, y_max, setup.y_grid, (special_point, setup.density)).locations()
        if setup.mid_point:
            for i in range(loc.size - 1):
                if loc[i] < special_point <= loc[i + 1]:
                    loc = loc + ((special_point - 0.5 * (loc[i + 1] - loc[i])) - loc[i])
                    break
        equity_mesher: Fdm1dMesher = Predefined1dMesher(loc.tolist())
        variance_mesher = FdmHestonVarianceMesher(setup.v_grid, process, 1.0)
        mesher = FdmMesherComposite(equity_mesher, variance_mesher)

        g = equity_mesher.locations()
        s_t = elementwise.exp(g - vol2) * df
        payoff = PlainVanillaPayoff(OptionType.Put, strike)

        def growing_payoff(x: float, payoff: PlainVanillaPayoff = payoff) -> float:
            return payoff(math.exp(x - vol2) * df)

        # the payoff is the same for all variances
        line: list[float] = []
        for i in range(setup.y_grid):
            inside = i not in (0, setup.y_grid - 1)
            if inside and setup.cell_avg and (s_t[i] < strike <= s_t[i + 1] or s_t[i - 1] < strike <= s_t[i]):
                g_min, g_max = float(0.5 * (g[i - 1] + g[i])), float(0.5 * (g[i + 1] + g[i]))
                integral = GaussLobattoIntegral(1000, 1e-12)(growing_payoff, g_min, g_max)
                line.append(integral / (g_max - g_min))
            else:
                line.append(payoff(float(s_t[i])))
        rhs = np.tile(np.array(line), setup.v_grid)

        op = _HestonNthOrderOp(setup.n_points, process, mesher)
        solver = FdmBackwardSolver(op, None, setup.scheme)
        rhs = solver.rollback(rhs, t, 0.0, setup.t_grid, 1) * r_ts.discount(maturity)
        interpolation = BicubicSpline(
            equity_mesher.locations(), variance_mesher.locations(), rhs.reshape(setup.v_grid, setup.y_grid)
        )
        fdm_price = interpolation(y, process.v0)

        option = VanillaOption(payoff, EuropeanExercise(maturity))
        option.set_pricing_engine(AnalyticHestonEngine(HestonModel(process), 192))
        diffs.append(option.npv() - fdm_price)
    return np.array(diffs)


class _MispricingCostFunction(CostFunction):
    def __init__(self, setup: _GridSetup, strikes: Array) -> None:
        self._setup, self._strikes = setup, strikes

    def values(self, x: Array) -> Array:
        try:
            return _price_report(self._setup._replace(alpha=float(x[0]), density=float(x[1])), self._strikes)
        except LibraryException:
            return np.full(2, 1000.0)


def test_higher_order_heston_option_pricing() -> None:
    strikes = np.array([50.0, 75.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0])
    setup = _GridSetup(3.87773, 0.043847, True, False, 5, 21, 20, 11, FdmSchemeDesc.crank_nicolson())
    problem = Problem(
        _MispricingCostFunction(setup, strikes), NoConstraint(), np.array([setup.alpha, setup.density])
    )
    LevenbergMarquardt().minimize(problem, EndCriteria(400, 40, 1.0e-4, 1.0e-4, 1.0e-4))
    alpha, density = problem.current_value.tolist()

    q = _price_report(setup._replace(alpha=alpha, density=density, y_grid=setup.y_grid // 2), strikes)
    p = _price_report(setup, strikes)
    ac, ap = (math.sqrt(dot_product(d, d) / d.size) for d in (q, p))
    # about 4 is expected
    assert math.log2(ac / ap) >= 3.6


def _price_quality(h: float) -> float:
    setup = _GridSetup(
        5.50966, 0.0130581, True, False, 5, 401, int(1 / h), 21, FdmSchemeDesc.crank_nicolson()
    )
    return abs(float(_price_report(setup, np.array([100.0]))[0]))


def test_higher_order_and_richardson_extrapolation() -> None:
    n1 = _price_quality(1.0 / 25)
    n3 = abs(RichardsonExtrapolation(_price_quality, 1.0 / 25, 4.0)(2.0))
    # about 5 is expected
    assert math.log2(n1 / n3) >= 4.9


def test_compare_first_derivative_op_non_uniform_grid() -> None:
    mesher = FdmMesherComposite(
        Predefined1dMesher(elementwise.exp(np.arange(7, dtype=np.float64) * 0.1).tolist())
    )
    fm = _dense(FirstDerivativeOp(0, mesher))
    dm = _dense(NthOrderDerivativeOp(0, 1, 3, mesher))
    # the boundary conditions are different
    assert float(np.max(np.abs(fm - dm)[1:-1])) < 1e-12


def test_compare_first_derivative_op_2d_uniform_grid() -> None:
    mesher = FdmMesherComposite(Uniform1dMesher(0.0, 0.6, 5), Uniform1dMesher(0.0, 1.6, 6))
    layout = mesher.layout()
    for direction in range(2):
        fm = _dense(FirstDerivativeOp(direction, mesher))
        dm = _dense(NthOrderDerivativeOp(direction, 1, 3, mesher))
        coordinates = layout.coordinates(direction)
        inside = (coordinates > 0) & (coordinates < layout.dim()[direction] - 1)
        assert float(np.max(np.abs(fm - dm)[inside])) < 1e-12, direction


def test_mixed_second_order_9_points_on_uniform_grid() -> None:
    m = Uniform1dMesher(0.0, 0.6, 5)
    mesher = FdmMesherComposite(m, m)
    dx, dy = (_sparse(NthOrderDerivativeOp(direction, 1, 3, mesher)) for direction in range(2))
    cc: Matrix = (dx @ dy).toarray()
    mm = _dense(SecondOrderMixedDerivativeOp(0, 1, mesher))
    n = m.size()
    inside = [i * n + j for i in range(1, n - 1) for j in range(1, n - 1)]
    assert float(np.max(np.abs(mm - cc)[np.ix_(inside, inside)])) < 1e-12
