"""Dynamics and trees of the Cox-Ingersoll-Ross models, and a swaption and a cap priced on them, against C++."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.cap_floor import CapFloorType
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.instruments.make_vanilla_swap import make_vanilla_swap
from pquantlib.instruments.swaption import Swaption
from pquantlib.models.shortrate.onefactor.cox_ingersoll_ross import CoxIngersollRoss
from pquantlib.models.shortrate.onefactor.extended_cox_ingersoll_ross import ExtendedCoxIngersollRoss
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.capfloor.tree_capfloor_engine import TreeCapFloorEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/model/shortrate/cir/dynamics")["cases"]
_TODAY = Date.from_ymd(15, Month.February, 2027)
_YEARS = TimeUnit.Years


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_dynamics_tree_and_prices(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    p, expected = case["inputs"], case["expected"]
    curve = InterpolatedZeroCurve([_TODAY, _TODAY + Period(20, _YEARS)], [0.03, 0.06], Actual365Fixed())
    if p["extended"]:
        model = ExtendedCoxIngersollRoss(curve, p["theta"], p["k"], p["sigma"], p["x0"])
    else:
        model = CoxIngersollRoss(p["x0"], p["theta"], p["k"], p["sigma"])

    dynamics = model.dynamics()
    process = dynamics.process
    tight(process.x0(), expected["x0"])
    tight(model.discount(2.0), expected["discount"])
    for point in expected["points"]:
        t, x = point["t"], point["x"]
        tight(dynamics.variable(t, x), point["variable"])
        tight(dynamics.short_rate(t, x), point["short_rate"])
        tight(process.drift_1d(t, x), point["drift"])
        tight(process.diffusion_1d(t, x), point["diffusion"])
        tight(process.expectation_1d(t, x, 0.25), point["expectation"])
        tight(process.variance_1d(t, x, 0.25), point["variance"])

    tree = model.tree(TimeGrid.regular(3.0, 6))
    nodes = {(n["i"], n["j"]): n for n in expected["nodes"]}
    assert sorted(nodes) == [(i, j) for i in range(6) for j in range(tree.size(i))]
    for (i, j), node in nodes.items():
        tight(tree.underlying(i, j), node["underlying"])
        tight(tree.discount(i, j), node["discount"])

    index = Euribor6M(curve)
    swap = make_vanilla_swap(
        Period(4, _YEARS), index, 0.045, Period(1, _YEARS), fixed_leg_day_count=Thirty360(Convention.BondBasis)
    )
    swaption = Swaption(swap, EuropeanExercise(_TODAY + Period(1, _YEARS)))
    swaption.set_pricing_engine(TreeSwaptionEngine(model, 50, curve))
    tight(swaption.npv(), expected["swaption"])
    cap = (
        MakeCapFloor(CapFloorType.Cap, Period(3, _YEARS), index, 0.05)
        .with_pricing_engine(TreeCapFloorEngine(model, 50, curve))
        .build()
    )
    tight(cap.npv(), expected["cap"])
