"""The trees of G2 and Black-Karasinski, node by node, and prices on them, against C++.

Reference: ``migration-harness/cpp/probes/java/models/shortrate/short_rate_trees_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise, EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.cap_floor import Cap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.methods.lattices.discretized_discount_bond import DiscretizedDiscountBond
from pquantlib.methods.lattices.tree_lattice import TreeLattice
from pquantlib.methods.lattices.trinomial_tree import TrinomialTree
from pquantlib.models.model import ShortRateModel
from pquantlib.models.parameter import TermStructureFittingParameter, TermStructureFittingParameterImpl
from pquantlib.models.shortrate.onefactor.black_karasinski import BlackKarasinski
from pquantlib.models.shortrate.onefactor.one_factor_model import ShortRateDynamics
from pquantlib.models.shortrate.short_rate_tree import ShortRateTree
from pquantlib.models.shortrate.two_factor_model import ShortRateDynamics as TwoFactorDynamics
from pquantlib.models.shortrate.two_factor_model import ShortRateTree as TwoFactorTree
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.pricingengines.capfloor.tree_capfloor_engine import TreeCapFloorEngine
from pquantlib.pricingengines.swap.tree_swap_engine import TreeVanillaSwapEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.testing import reference_reader
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/models/shortrate/short/rate/trees")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_DC = Actual365Fixed()
_CURVE = ZeroCurve(
    [_TODAY + Period(n, TimeUnit.Years) for n in (0, 1, 3, 5, 10)], [0.01, 0.015, 0.022, 0.026, 0.031], _DC
)
_GRID = TimeGrid.with_mandatory_and_steps([0.4, 1.0, 1.1, 2.5], 10)
_WHOLE = TimeGrid.regular(_CURVE.max_time(), 50)


def _compare(name: str, f: Callable[[], object]) -> None:
    check(outcome(f), _CASES[name], name)


def _g2(rho: float) -> G2:
    return G2(_CURVE, 0.1, 0.01, 0.25, 0.013, rho)


def _nodes(tree: TreeLattice, slices: int) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for i in range(slices):
        size = tree.size(i)
        branches = [(j, b) for j in range(size) for b in range(tree.n_branches)]
        result.append(
            {
                "size": size,
                "discounts": [tree.discount(i, j) for j in range(size)],
                "probabilities": [tree.probability(i, j, b) for j, b in branches],
                "descendants": [tree.descendant(i, j, b) for j, b in branches],
                "state prices": tree.state_prices(i),
            }
        )
    return result


def _bond(tree: TreeLattice, maturity: float) -> float:
    asset = DiscretizedDiscountBond()
    asset.initialize(tree, maturity)
    asset.rollback(0.0)
    return asset.present_value()


@pytest.mark.parametrize(("name", "rho"), [("negative", -0.6), ("no", 0.0), ("positive", 0.35)])
def test_g2_tree(name: str, rho: float) -> None:
    name = f"g2/{name} correlation/"
    tree = _g2(rho).tree(_GRID)
    _compare(name + "nodes", lambda: _nodes(tree, 4))
    _compare(name + "discount bonds", lambda: [_bond(tree, t) for t in (0.4, 1.1, 2.5)])


@pytest.mark.parametrize(("name", "rho"), [("negative", -0.6), ("no", 0.0), ("positive", 0.35)])
def test_process_of_both_variables(name: str, rho: float) -> None:
    dynamics = _g2(rho).dynamics()
    process = dynamics.process()
    x = np.array([0.01, -0.02])
    actual = {
        "size": process.size(),
        "factors": process.factors(),
        "start": process.initial_values(),
        "drift": process.drift(1.0, x),
        "diffusion": process.diffusion(1.0, x).ravel(),
        "covariance": process.covariance(1.0, x, 0.5).ravel(),
        "short rate": dynamics.short_rate(1.0, 0.01, -0.02),
    }
    _compare(f"g2/{name} correlation/process", lambda: actual)


def test_g2_tree_refuses() -> None:
    tree = _g2(0.1).tree(_GRID)
    _compare("g2/grid of the lattice", lambda: tree.grid(1.0))
    _compare("g2/after the last time", lambda: _bond(tree, 3.0))


class _Rates(ShortRateDynamics):
    def __init__(self, phi: TermStructureFittingParameter, a: float, sigma: float) -> None:
        super().__init__(OrnsteinUhlenbeckProcess(a, sigma))
        self._phi = phi

    def variable(self, t: float, r: float) -> float:
        return math.log(r) - self._phi(t)

    def short_rate(self, t: float, variable: float) -> float:
        return math.exp(variable + self._phi(t))


def _numerical_fit() -> ShortRateTree:
    phi = TermStructureFittingParameter(_CURVE)
    dynamics = _Rates(phi, 0.1, 0.25)
    impl = phi.impl
    assert isinstance(impl, TermStructureFittingParameterImpl)
    return ShortRateTree(TrinomialTree(dynamics.process, _GRID), dynamics, _GRID, impl)


@pytest.mark.parametrize("name", ["black-karasinski/", "numerical fit/"])
def test_log_normal_tree(name: str) -> None:
    tree = _numerical_fit() if name == "numerical fit/" else BlackKarasinski(_CURVE, 0.1, 0.25).tree(_GRID)
    _compare(name + "nodes", lambda: _nodes(tree, _GRID.size() - 1))
    _compare(name + "discount bonds", lambda: [_bond(tree, t) for t in (0.4, 1.1, 2.5)])


def test_dynamics_of_black_karasinski() -> None:
    """They fit the model on fifty steps up to the end of the curve, and a tree fits the same parameter again."""
    model = BlackKarasinski(_CURVE, 0.1, 0.25)
    name = "black-karasinski/"

    def rates(dynamics: ShortRateDynamics, grid: TimeGrid) -> list[float]:
        return [dynamics.short_rate(grid[i], 0.1) for i in range(grid.size() - 1)]

    dynamics = model.dynamics()
    _compare(name + "short rates", lambda: rates(dynamics, _WHOLE))
    _compare(name + "variable", lambda: dynamics.variable(_WHOLE[3], 0.04))
    _compare(name + "between the times", lambda: dynamics.short_rate(0.123, 0.0))
    tree = model.tree(_GRID)
    _compare(name + "dynamics after a tree", lambda: dynamics.short_rate(_WHOLE[3], 0.0))
    _compare(name + "dynamics on the grid of the tree", lambda: rates(dynamics, _GRID))
    model.dynamics()
    _compare(name + "tree after new dynamics", lambda: _bond(tree, 2.5))
    model.set_params(np.array([0.2, 0.15]))
    _compare(name + "other parameters", lambda: rates(model.dynamics(), _WHOLE))


@pytest.mark.parametrize("name", ["g2/", "black-karasinski/"])
def test_prices(name: str) -> None:
    model: ShortRateModel = _g2(-0.6) if name == "g2/" else BlackKarasinski(_CURVE, 0.1, 0.25)
    euribor = Euribor(Period(6, TimeUnit.Months), _CURVE)
    calendar = TARGET()
    modified = BusinessDayConvention.ModifiedFollowing
    expiry = calendar.advance(_TODAY, 1, TimeUnit.Years)
    start = calendar.advance(expiry, 2, TimeUnit.Days)

    def schedule(tenor: Period) -> Schedule:
        end = calendar.advance(start, 5, TimeUnit.Years)
        return Schedule.from_rule(start, end, tenor, calendar, modified, modified, DateGeneration.Forward, False)

    annual, semiannual = schedule(Period(1, TimeUnit.Years)), schedule(Period(6, TimeUnit.Months))
    grid = TimeGrid.with_mandatory_and_steps([_DC.year_fraction(_TODAY, d) for d in (expiry, *semiannual.dates)], 20)
    exercises = {
        "european": EuropeanExercise(expiry),
        "bermudan": BermudanExercise([expiry, annual.dates[1], annual.dates[3]]),
    }
    for side, swap_type in (("payer", SwapType.Payer), ("receiver", SwapType.Receiver)):
        swap = VanillaSwap(
            swap_type, 1.0e6, annual, 0.032, Thirty360(Convention.BondBasis), semiannual, euribor, 0.0, Actual360()
        )
        for option, exercise in exercises.items():
            swaption = Swaption(swap, exercise)
            swaption.set_pricing_engine(TreeSwaptionEngine(model, 20))
            _compare(f"{name}{option} {side} swaption", swaption.npv)
            swaption.set_pricing_engine(TreeSwaptionEngine(model, grid))
            _compare(f"{name}{option} {side} swaption on a grid", swaption.npv)
        swap.set_pricing_engine(TreeVanillaSwapEngine(model, 20))
        _compare(f"{name}{side} swap", swap.npv)
    leg = IborLeg(semiannual, euribor).with_notionals(1.0e6).with_payment_day_counter(Actual360()).build()
    cap = Cap(leg, [0.032])
    cap.set_pricing_engine(TreeCapFloorEngine(model, 20))
    _compare(name + "cap", cap.npv)


@pytest.mark.parametrize("rho", [-0.75, 0.4])
def test_g2_tree_rolls_back_as_node_by_node(rho: float) -> None:
    """The rollback of all nodes at once gives every digit of the one that goes from node to node as in C++."""
    tree = _g2(rho).tree(_GRID)
    assert isinstance(tree, TreeLattice)
    for i in range(len(_GRID) - 1):
        values = np.sin(np.arange(tree.size(i + 1), dtype=np.float64))
        assert np.array_equal(tree.stepback(i, values), TreeLattice.stepback(tree, i, values))


def test_dynamics_without_arrays_serves_a_tree() -> None:
    """A dynamics needs only the short rate of one node, as in C++."""

    class Dynamics(TwoFactorDynamics):
        def short_rate(self, t: float, x: float, y: float) -> float:
            return 0.02 if t < 1.0 else max(x + y, 0.0)

    x, y = OrnsteinUhlenbeckProcess(0.1, 0.01), OrnsteinUhlenbeckProcess(0.25, 0.013)
    tree = TwoFactorTree(TrinomialTree(x, _GRID), TrinomialTree(y, _GRID), Dynamics(x, y, 0.3))
    for i in range(len(_GRID) - 1):
        values = np.cos(np.arange(tree.size(i + 1), dtype=np.float64))
        assert np.array_equal(tree.stepback(i, values), TreeLattice.stepback(tree, i, values))
