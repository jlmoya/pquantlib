"""Electricity, storage, spread options and virtual power plants.

# C++ parity: test-suite/vpp.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable

import numpy as np
import pytest

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exercise import BermudanExercise, EuropeanExercise
from pquantlib.experimental.finitedifferences.dyn_prog_vpp_intrinsic_value_engine import (
    DynProgVPPIntrinsicValueEngine,
)
from pquantlib.experimental.finitedifferences.fd_kluge_ext_ou_spread_engine import FdKlugeExtOUSpreadEngine
from pquantlib.experimental.finitedifferences.fd_simple_ext_ou_storage_engine import (
    FdSimpleExtOUStorageEngine,
)
from pquantlib.experimental.finitedifferences.fd_simple_kluge_ext_ou_vpp_engine import (
    FdSimpleKlugeExtOUVPPEngine,
)
from pquantlib.experimental.finitedifferences.fdm_kluge_ext_ou_op import FdmKlugeExtOUOp
from pquantlib.experimental.finitedifferences.fdm_vpp_step_condition import (
    FdmVPPStepCondition,
    FdmVPPStepConditionMesher,
)
from pquantlib.experimental.finitedifferences.fdm_vpp_step_condition_factory import FdmVPPStepConditionFactory
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_storage_option import VanillaStorageOption
from pquantlib.experimental.finitedifferences.vanilla_vpp_option import (
    VanillaVPPOption,
    VanillaVPPOptionArguments,
)
from pquantlib.experimental.processes.ext_ou_with_jumps_process import ExtOUWithJumpsProcess
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    Discretization,
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.experimental.processes.geman_roncoroni_process import GemanRoncoroniProcess
from pquantlib.experimental.processes.kluge_ext_ou_process import KlugeExtOUProcess
from pquantlib.instruments.basket_option import AverageBasketPayoff, BasketOption
from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.general_linear_least_squares import GeneralLinearLeastSquares
from pquantlib.math.matrixutilities.sparse_matrix import prod
from pquantlib.math.randomnumbers.inverse_cumulative_rng import InverseCumulativeRng
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.methods.finitedifferences.meshers.exponential_jump_1d_mesher import ExponentialJump1dMesher
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.fdm_simple_process_1d_mesher import FdmSimpleProcess1dMesher
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.montecarlo.lsm_basis_system import LsmBasisSystem, PolynomialType
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.processes.stochastic_process import StochasticProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_TODAY = Date.from_ymd(18, Month.December, 2011)
_DC = ActualActual(Convention.ISDA)
_ADDON = 3.0
type _Shape = list[tuple[float, float]]

# One week of hourly gas and power forwards.
# fmt: off
_FUEL = [
    20.74, 21.65, 20.78, 21.58, 21.43, 20.82, 22.02, 21.52,
    21.02, 21.46, 21.75, 20.69, 22.16, 20.38, 20.82, 20.68,
    20.57, 21.92, 22.04, 20.45, 20.75, 21.92, 20.53, 20.67,
    20.88, 21.02, 20.82, 21.67, 21.82, 22.12, 20.45, 20.74,
    22.39, 20.95, 21.71, 20.70, 20.94, 21.59, 22.33, 21.13,
    21.50, 21.42, 20.56, 21.23, 21.37, 21.90, 20.62, 21.17,
    21.86, 22.04, 22.05, 21.00, 20.70, 21.12, 21.26, 22.40,
    21.31, 22.24, 21.96, 21.02, 21.71, 20.48, 21.36, 21.75,
    21.90, 20.44, 21.26, 22.29, 20.34, 21.79, 21.66, 21.50,
    20.76, 20.27, 20.84, 20.24, 21.97, 20.52, 20.98, 21.40,
    20.39, 20.71, 20.78, 20.30, 21.56, 21.72, 20.27, 21.57,
    21.82, 20.57, 21.33, 20.51, 22.32, 21.99, 20.57, 22.11,
    21.56, 22.24, 20.62, 21.70, 21.11, 21.19, 21.79, 20.46,
    22.21, 20.82, 20.52, 22.29, 20.71, 21.45, 22.40, 20.63,
    20.95, 21.97, 22.20, 20.67, 21.01, 22.25, 20.76, 21.33,
    20.49, 20.33, 21.94, 20.64, 20.99, 21.09, 20.97, 22.17,
    20.72, 22.06, 20.86, 21.40, 21.75, 20.78, 21.79, 20.47,
    21.19, 21.60, 20.75, 21.36, 21.61, 20.37, 21.67, 20.28,
    22.33, 21.37, 21.33, 20.87, 21.25, 22.01, 22.08, 20.81,
    20.70, 21.84, 21.82, 21.68, 21.24, 22.36, 20.83, 20.64,
    21.03, 20.57, 22.34, 20.96, 21.54, 21.26, 21.43, 22.39,
]
_POWER = [
    40.40, 36.71, 31.87, 25.81, 31.61, 35.00, 46.22, 60.68,
    42.45, 38.01, 33.84, 29.79, 31.84, 38.53, 49.23, 59.92,
    43.85, 37.47, 34.89, 29.99, 30.85, 29.19, 29.25, 38.67,
    36.90, 25.93, 22.12, 20.19, 17.19, 19.29, 13.51, 18.14,
    33.76, 30.48, 25.63, 18.01, 23.86, 32.41, 48.56, 64.69,
    38.42, 39.31, 32.73, 29.97, 31.41, 35.02, 46.85, 58.12,
    39.14, 35.42, 32.61, 28.76, 29.41, 35.83, 46.73, 61.41,
    61.01, 59.43, 60.43, 66.29, 62.79, 62.66, 57.66, 51.63,
    62.18, 60.53, 61.94, 64.86, 59.57, 58.15, 53.74, 48.36,
    45.64, 51.21, 51.54, 50.79, 54.50, 49.92, 41.58, 39.81,
    28.86, 37.42, 39.78, 42.36, 45.67, 36.84, 33.91, 28.75,
    62.97, 63.84, 62.91, 68.77, 64.33, 61.95, 59.12, 54.89,
    63.62, 60.90, 66.57, 69.51, 64.71, 59.89, 57.28, 57.10,
    65.09, 63.82, 67.52, 70.51, 65.59, 59.36, 58.22, 54.64,
    52.17, 53.02, 57.12, 53.50, 53.16, 49.21, 52.21, 40.96,
    49.01, 47.94, 49.89, 53.83, 52.96, 50.33, 51.72, 46.99,
    39.06, 47.99, 47.91, 52.35, 48.51, 47.39, 50.45, 43.66,
    25.62, 35.76, 42.76, 46.51, 45.62, 46.79, 48.76, 41.00,
    52.65, 55.57, 57.67, 56.79, 55.15, 54.74, 50.31, 47.49,
    53.72, 55.62, 55.89, 58.11, 54.46, 52.92, 49.61, 44.68,
    51.59, 57.44, 56.50, 55.12, 57.22, 54.61, 49.92, 45.20,
]
# fmt: on


@pytest.fixture(autouse=True)
def evaluation_date() -> None:
    ObservableSettings().evaluation_date = _TODAY


def _kluge_ext_ou() -> KlugeExtOUProcess:
    ou = ExtendedOrnsteinUhlenbeckProcess(7.0, 1.4, 0.0, lambda _t: 0.0)
    power = ExtOUWithJumpsProcess(ou, 0.0, 200.0, 4.0, 1.0 / 0.2)
    gas = ExtendedOrnsteinUhlenbeckProcess(4.45, math.sqrt(1.3), 0.0, lambda _t: 0.0)
    return KlugeExtOUProcess(0.7, power, gas)


def _generator(process: StochasticProcess, grid: TimeGrid, seed: int) -> MultiPathGenerator:
    rsg = PseudoRandom.make_sequence_generator(process.factors() * (len(grid) - 1), seed)
    return MultiPathGenerator(process, grid, rsg, False)


def _check(failures: list[str], name: str, value: float, expected: float, tolerance: float) -> None:
    if not abs(value - expected) <= tolerance:
        failures.append(f"{name}: {value}, expected {expected} within {tolerance}")


def test_geman_roncoroni_process() -> None:
    """Geman and Roncoroni, Understanding the Fine Structure of Electricity Prices."""
    rates = flat_rate(0.03, _DC, _TODAY)
    power = GemanRoncoroniProcess(
        3.3, 3.1, 0.05, -0.09, 0.07, -0.40, -0.40, 1.6, 1.0, 0.5, 10.0, -7.0, -0.3, 35.0, 9.0, 0.10, 1.9
    )
    gas = ExtendedOrnsteinUhlenbeckProcess(
        5.0, math.sqrt(1.4), 1.1, lambda t: 1.0 + 0.08 * t, Discretization.Trapezodial
    )
    process = StochasticProcessArray([power, gas], np.array([[1.0, 0.25], [0.25, 1.0]]))
    steps_per_year = 250
    steps = 10 * steps_per_year
    generator = _generator(process, TimeGrid.regular(10.0, steps), 421)
    discounts = np.array([rates.discount(i / steps_per_year) for i in range(1, steps + 1)])
    trials = 250
    npv, on_time = GeneralStatistics(), GeneralStatistics()
    for _ in range(trials):
        path = generator.next().value
        spread = elementwise.exp(path[0].values[1:]) - 8.0 * elementwise.exp(path[1].values[1:])
        npv.add(float(np.cumsum(np.maximum(0.0, spread) * discounts)[-1]))
        on_time.add_sequence((spread > 0.0).astype(np.float64).tolist())

    failures: list[str] = []
    _check(failures, "plant value", npv.mean(), 12500.0, 3 * npv.error_estimate())
    p = on_time.mean()
    _check(failures, "time on", p, 0.43, 3 * (math.sqrt(p * (1 - p)) / trials))
    assert not failures, "\n".join(failures)


def test_simple_ext_ou_storage_engine() -> None:
    maturity = _TODAY + Period(12, TimeUnit.Months)
    exercise = BermudanExercise([_TODAY + i for i in range(1, maturity - _TODAY + 1)])
    process = ExtendedOrnsteinUhlenbeckProcess(1.0, 0.5, 3.0, lambda _t: 3.0)
    option = VanillaStorageOption(exercise, 50.0, 0.0, 1.0)
    option.set_pricing_engine(FdSimpleExtOUStorageEngine(process, flat_rate(0.1, _DC, _TODAY), 1, 25))
    assert abs(option.npv() - 69.5755) <= 5e-2


def test_kluge_ext_ou_spread_option() -> None:
    date = _TODAY + Period(1, TimeUnit.Years)
    maturity = _DC.year_fraction(_TODAY, date)
    ou = ExtendedOrnsteinUhlenbeckProcess(1.0, 2.0, 3.0, lambda _t: 3.0)
    power = ExtOUWithJumpsProcess(ou, 0.0, 5.0, 1.0, 2.0)
    gas = ExtendedOrnsteinUhlenbeckProcess(
        1.0, math.sqrt(1.4), 3.0, lambda t: 3.0 + 0.0 * t, Discretization.Trapezodial
    )
    process = KlugeExtOUProcess(0.5, power, gas)
    payoff = AverageBasketPayoff(PlainVanillaPayoff(OptionType.Call, 0.0), [1.0, -2.0])
    option = BasketOption(payoff, EuropeanExercise(date))
    option.set_pricing_engine(FdKlugeExtOUSpreadEngine(process, flat_rate(0.0, _DC, _TODAY), 5, 200, 50, 20))

    generator = _generator(process, TimeGrid.regular(maturity, 50), 1234)
    npv = GeneralStatistics()
    for _ in range(20_000):
        path = generator.next().value
        npv.add(payoff.evaluate([math.exp(path[0].back() + path[1].back()), math.exp(path[2].back())]))
    calculated = option.npv()
    assert abs(npv.mean() - calculated) <= 3 * npv.error_estimate(), (
        calculated,
        npv.mean(),
        npv.error_estimate(),
    )


def test_vpp_intrinsic_value() -> None:
    exercise = SwingExercise.from_range(_TODAY, _TODAY + 6, 3600)
    # Mixed integer programming values from the GNU Linear Programming Kit.
    efficiency = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.9]
    expected = [0.0, 2056.04, 11145.577778, 26452.04, 44512.461818, 62000.626667, 137591.911111]
    failures: list[str] = []
    for eff, value in zip(efficiency, expected, strict=True):
        option = VanillaVPPOption(1.0 / eff, 8.0, 40.0, 2, 2, 20.0, 100.0, exercise)
        option.set_pricing_engine(DynProgVPPIntrinsicValueEngine(_FUEL, _POWER, _ADDON, flat_rate(0.0, _DC)))
        _check(failures, f"efficiency {eff}", option.npv(), value, 1e-4)
    assert not failures, "\n".join(failures)


def test_kluge_ext_ou_matrix_decomposition() -> None:
    process = _kluge_ext_ou()
    kluge = process.get_kluge_process()
    mesh = FdmMesherComposite(
        FdmSimpleProcess1dMesher(50, kluge.get_extended_ornstein_uhlenbeck_process(), 1.0),
        ExponentialJump1dMesher(20, kluge.beta(), kluge.jump_intensity(), kluge.eta()),
        FdmSimpleProcess1dMesher(20, process.get_ext_ou_process(), 1.0),
    )
    op = FdmKlugeExtOUOp(mesh, process, flat_rate(0.0, _DC, _TODAY), 16)
    op.set_time(0.1, 0.2)
    rng = InverseCumulativeRng(MersenneTwisterUniformRng(12345))
    x = np.array([rng.next().value for _ in range(mesh.layout().size())])
    full = op.apply(x)
    mixed = op.apply_mixed(x)
    parts = op.to_matrix_decomp()
    failures: list[str] = []

    def compare(name: str, expected: Array, result: Array, scale: Array) -> None:
        diff = np.abs(expected - result)
        for i in np.flatnonzero(~((diff <= 1e-9) | (diff <= np.abs(scale) * 1e-9))):
            failures.append(f"{name}[{i}]: {result[i]}, expected {expected[i]}, difference {diff[i]}")

    compare("apply", full, prod(op.to_matrix(), x), full)
    # C++ uses the full operator for the relative limit on the mixed part too.
    compare("mixed", mixed, prod(parts[-1], x), full)
    for i in range(3):
        direction = op.apply_direction(i, x)
        compare(f"direction {i}", direction, prod(parts[i], x), direction)
    assert not failures, "\n".join(failures)


def _shapes(process: KlugeExtOUProcess) -> tuple[_Shape, _Shape]:
    power = process.get_kluge_process()
    ou = power.get_extended_ornstein_uhlenbeck_process()
    gas = process.get_ext_ou_process()
    beta, eta, intensity = power.beta(), power.eta(), power.jump_intensity()
    alpha, sx = ou.speed(), ou.volatility()
    kappa, su = gas.speed(), gas.volatility()
    fuel_shape: _Shape = []
    power_shape: _Shape = []
    for i, (fuel_price, power_price) in enumerate(zip(_FUEL, _POWER, strict=True)):
        t = (i + 1) / (365 * 24.0)
        gs = math.log(fuel_price) - su * su / (4 * kappa) * (1 - math.exp(-2 * kappa * t))
        ps = (
            math.log(power_price)
            - sx * sx / (4 * alpha) * (1 - math.exp(-2 * alpha * t))
            - intensity / beta * math.log((eta - math.exp(-beta * t)) / (eta - 1.0))
        )
        fuel_shape.append((t, gs))
        power_shape.append((t, ps))
    return fuel_shape, power_shape


class _PathPrices:
    """Fuel and spark spread at each exercise time, with one column per path."""

    def __init__(
        self,
        generator: MultiPathGenerator,
        count: int,
        grid: TimeGrid,
        heat_rate: float,
        shapes: tuple[_Shape, _Shape],
        *,
        antithetic: bool = False,
    ) -> None:
        paths = np.empty((3, count, len(grid)))
        for i in range(count):
            path = (generator.antithetic() if antithetic and i % 2 else generator.next()).value
            for j in range(3):
                paths[j, i] = path[j].values

        self.fuel: dict[float, Array] = {}
        self.spread: dict[float, Array] = {}
        fuel, power = shapes
        for t in grid.times[1:]:
            # The path index truncates to hours. Both shapes use lower_bound instead.
            hour = int(t * 365 * 24)
            key = (t - math.sqrt(QL_EPSILON), 0.0)
            assert key[0] <= min(fuel[-1][0], power[-1][0]), f"invalid time {t}"
            g = fuel[bisect_left(fuel, key)][1]
            f = power[bisect_left(power, key)][1]
            self.fuel[t] = elementwise.exp(paths[2, :, hour] + g)
            self.spread[t] = (
                elementwise.exp(f + paths[0, :, hour] + paths[1, :, hour]) - heat_rate * self.fuel[t]
            )
        self.count = count

    def condition(self, factory: FdmVPPStepConditionFactory) -> FdmVPPStepCondition:
        # The path axis batches independent copies of the same one-dimensional state mesh.
        mesher = FdmMesherComposite(Uniform1dMesher(0.0, 1.0, self.count), factory.state_mesher())
        return factory.build(
            FdmVPPStepConditionMesher(1, mesher, state_independent_prices=True),
            _ADDON,
            lambda point, t: float(self.fuel[t][point.index]),
            lambda point, t: float(self.spread[t][point.index]),
        )


def _design(basis: list[Callable[[Array], float]], spread: Array) -> Array:
    return np.array([[fn(x) for fn in basis] for x in spread[:, None]])


def _continuation(design: Array, coefficients: Array) -> Array:
    # Sum in basis order for every state and path.
    values = np.zeros((coefficients.shape[1], len(design)))
    for i, row in enumerate(coefficients):
        values += row[:, None] * design[:, i]
    return values


def _calibrate(
    paths: _PathPrices,
    factory: FdmVPPStepConditionFactory,
    grid: TimeGrid,
    basis: list[Callable[[Array], float]],
) -> dict[float, Array]:
    step = paths.condition(factory)
    prices = np.zeros((step.n_states(), paths.count))
    coefficients: dict[float, Array] = {}
    for t in reversed(grid.times[1:]):
        design = _design(basis, paths.spread[t])
        coefficients[t] = GeneralLinearLeastSquares.coefficients_for(design, prices.T)
        prices = _continuation(design, coefficients[t])
        step.apply_to(prices.ravel(), t)
    return coefficients


def _rollback(
    option: VanillaVPPOption,
    paths: _PathPrices,
    grid: TimeGrid,
    basis: list[Callable[[Array], float]],
    coefficients: dict[float, Array],
) -> Array:
    """Use the fitted continuation values to select the realized cash flows."""
    up = option.t_min_up()
    off = 2 * up
    state = np.zeros((off + option.t_min_down(), paths.count))
    for t in reversed(grid.times[1:]):
        spread = paths.spread[t]
        cost = option.start_up_fix_cost() + (paths.fuel[t] + _ADDON) * option.start_up_fuel()
        cont = _continuation(_design(basis, spread), coefficients[t])
        margin = spread - option.heat_rate() * _ADDON
        for values in (state, cont):
            values[:up] += option.p_min() * margin
            values[up:off] += option.p_max() * margin

        result = np.empty_like(state)
        result[: up - 1] = np.where(cont[1:up] > cont[up + 1 : off], state[1:up], state[up + 1 : off])
        stop = cont[off] >= np.maximum(cont[up - 1], cont[off - 1])
        result[up - 1] = np.where(cont[up - 1] >= cont[off - 1], state[up - 1], state[off - 1])
        result[up - 1, stop] = state[off, stop]
        result[up:off] = result[:up]
        result[off:-1] = state[off + 1 :]
        stay_off = cont[-1] >= np.maximum(cont[0], cont[up]) - cost
        result[-1] = np.where(cont[0] > cont[up], state[0], state[up]) - cost
        result[-1, stay_off] = state[-1, stay_off]
        state = result
    return state[-1]


def test_vpp_pricing() -> None:
    exercise = SwingExercise.from_range(_TODAY, _TODAY + 6, 3600)
    option = VanillaVPPOption(2.5, 8.0, 40.0, 6, 2, 20.0, 100.0, exercise)
    process = _kluge_ext_ou()
    rates = flat_rate(0.0, _DC, _TODAY)
    shapes = _shapes(process)
    failures: list[str] = []

    option.set_pricing_engine(DynProgVPPIntrinsicValueEngine(_FUEL, _POWER, _ADDON, flat_rate(0.0, _DC)))
    _check(failures, "intrinsic", option.npv(), 2056.04, 0.1)
    option.set_pricing_engine(FdSimpleKlugeExtOUVPPEngine(process, rates, *shapes, _ADDON, 1, 25, 11, 10))
    fdm = option.npv()
    _check(failures, "finite differences", fdm, 5217.68, 0.1)

    args = VanillaVPPOptionArguments()
    option.setup_arguments(args)
    factory = FdmVPPStepConditionFactory(args)
    grid = TimeGrid.regular(_DC.year_fraction(_TODAY, exercise.last_date() + 1), len(exercise.dates()))
    generator = _generator(process, grid, 1234)
    trials = 2500
    paths = _PathPrices(generator, trials, grid, option.heat_rate(), shapes)
    step = paths.condition(factory)
    state = np.zeros((step.n_states(), trials))
    for j in range(len(grid) - 1, 0, -1):
        step.apply_to(state.ravel(), grid[j])
        state *= rates.discount(grid[j]) / rates.discount(grid[j - 1])
    npv = GeneralStatistics()
    npv.add_sequence(state[-1].tolist())
    _check(failures, "perfect foresight", npv.mean(), 5250.0, 3 * npv.error_estimate())
    npv.reset()

    # The simplified Longstaff-Schwartz scheme fits the prices before each state transition.
    calibration = _PathPrices(generator, 1000, grid, option.heat_rate(), shapes)
    basis = LsmBasisSystem.multi_path_basis_system(1, 5, PolynomialType.Monomial)
    coefficients = _calibrate(calibration, factory, grid, basis)
    paired = _PathPrices(generator, trials, grid, option.heat_rate(), shapes, antithetic=True)
    values = _rollback(option, paired, grid, basis, coefficients)
    npv.add_sequence((0.5 * values[::2] + 0.5 * values[1::2]).tolist())
    _check(failures, "Longstaff-Schwartz vs finite differences", npv.mean(), fdm, 3 * npv.error_estimate())
    assert not failures, "\n".join(failures)
