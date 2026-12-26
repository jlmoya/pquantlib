"""The tree of the generalized Hull-White model, and what is priced on it.

References: ``migration-harness/cpp/probes/java/experimental/shortrate/generalized_hull_white_tree_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise
from pquantlib.experimental.shortrate.generalized_hull_white import GeneralizedHullWhite
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math import ieee
from pquantlib.math.interpolations.backward_flat import BackwardFlat
from pquantlib.math.interpolations.linear import Linear
from pquantlib.methods.lattices.discretized_discount_bond import DiscretizedDiscountBond
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.testing.reference_reader import load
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

_CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/experimental/shortrate/generalized/hull/white/tree")["cases"]
}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_DC: Final = Actual365Fixed()


def _years(n: int) -> Date:
    return _TODAY + Period(n, TimeUnit.Years)


def _curve() -> ZeroCurve:
    return ZeroCurve([_TODAY, *(_years(n) for n in (1, 5, 10, 30))], [0.01, 0.015, 0.025, 0.03, 0.028], _DC)


def _model(name: str) -> GeneralizedHullWhite:
    one, two, three = [_TODAY], [_TODAY, _years(2)], [_years(1), _years(2), _years(4)]
    match name:
        case "constant":
            return GeneralizedHullWhite(_curve(), 0.1, 0.012)
        case "piecewise":
            return GeneralizedHullWhite.piecewise(_curve(), two, three, [0.1, 0.2], [0.010, 0.015, 0.008])
        case "exponential":
            return GeneralizedHullWhite.piecewise(_curve(), one, two, [0.1], [0.2, 0.3], ieee.log, ieee.exp)
        case _:
            return GeneralizedHullWhite.piecewise(
                _curve(), two, three, [0.1, 0.2], [0.010, 0.015, 0.008], speed_traits=BackwardFlat(),
                vol_traits=Linear(),
            )


_GRIDS: Final[dict[str, Callable[[], TimeGrid]]] = {
    "regular": lambda: TimeGrid.regular(5.0, 20),
    "mandatory": lambda: TimeGrid.with_mandatory_and_steps([0.3, 1.0, 2.5, 5.0], 12),
}
_MODELS: Final = ("constant", "piecewise", "exponential", "backward flat")


@pytest.fixture(autouse=True)
def _today() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize("kind", _GRIDS)
def test_tree(name: str, kind: str) -> None:
    grid = _GRIDS[kind]()
    tree = _model(name).tree(grid)
    nodes: list[dict[str, Any]] = []
    for i in (0, 1, 4, len(grid) - 2):
        last = tree.size(i) - 1
        prices = tree.state_prices(i)
        nodes.append(
            {
                "size": tree.size(i),
                "underlying": [tree.underlying(i, 0), tree.underlying(i, last)],
                "discount": [tree.discount(i, 0), tree.discount(i, last)],
                "state price": [float(prices[0]), float(prices[last // 2])],
            }
        )
    bonds: list[float] = []
    for t in (1.0, 2.5, 5.0):
        bond = DiscretizedDiscountBond()
        bond.initialize(tree, t)
        bond.rollback(0.0)
        bonds.append(bond.present_value())
    check({"nodes": nodes, "bonds": bonds}, _CASES[f"{name}/{kind}"])


@pytest.mark.parametrize("name", _MODELS)
def test_bermudan_swaption(name: str) -> None:
    calendar = TARGET()
    curve = _curve()
    expiry = calendar.advance(_TODAY, 1, TimeUnit.Years)
    start = calendar.advance(expiry, 2, TimeUnit.Days)
    end = calendar.advance(start, 4, TimeUnit.Years)
    following = BusinessDayConvention.ModifiedFollowing

    def schedule(months: int) -> Schedule:
        tenor = Period(months, TimeUnit.Months)
        return Schedule.from_rule(start, end, tenor, calendar, following, following, DateGeneration.Forward, False)

    annual = schedule(12)
    index = Euribor6M(curve)
    swap = VanillaSwap(
        SwapType.Payer, 1.0e6, annual, 0.03, Thirty360(Convention.BondBasis), schedule(6), index, 0.0,
        index.day_counter(),
    )
    swaption = Swaption(swap, BermudanExercise([expiry, annual.date(1) - 3, annual.date(2) - 2]))
    swaption.set_pricing_engine(TreeSwaptionEngine(_model(name), 25))
    check(swaption.npv(), _CASES[f"{name}/swaption"])


@pytest.mark.parametrize("name", _MODELS)
def test_formulas(name: str) -> None:
    model = _model(name)
    seen = [model.discount_bond_option(OptionType.Call, 0.9, 1.5, 4.0), model.discount_bond_scalar(1.5, 4.0, 0.02)]
    check(seen, _CASES[f"{name}/bond option"])


def test_an_exponential_model_has_no_negative_rates() -> None:
    curve = FlatForward.from_rate(_TODAY, -0.01, _DC)
    model = GeneralizedHullWhite.piecewise(curve, [_TODAY], [_TODAY], [0.1], [0.2], ieee.log, ieee.exp)
    assert outcome(lambda: model.tree(TimeGrid.regular(1.0, 4))) == _CASES["negative rates"]
