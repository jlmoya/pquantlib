"""G2 is an ``AffineModel``, as in C++: bond options, and caps and floors with ``AnalyticCapFloorEngine``.

Reference: ``migration-harness/cpp/probes/java/models/shortrate/g2_affine_model_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.cap_floor import CapFloorType
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.models.model import AffineModel
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.capfloor.analytic_capfloor_engine import AnalyticCapFloorEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/models/shortrate/g2/affine/model")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_NAMES = ["g2", "hull-white"]


def _curve(rate: float) -> FlatForward:
    ObservableSettings().evaluation_date = _TODAY
    return FlatForward.from_rate(_TODAY, rate, Actual365Fixed())


def _model(name: str) -> AffineModel:
    curve = _curve(0.03)
    return G2(curve, 0.05, 0.01, 0.3, 0.012, -0.7) if name == "g2" else HullWhite(curve, 0.05, 0.01)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("option_type", [OptionType.Call, OptionType.Put])
def test_options_on_discount_bonds(name: str, option_type: OptionType) -> None:
    model = _model(name)
    case = f"{name} {option_type.name.lower()}"
    actual = [
        model.discount_bond_option(option_type, 0.9, 1.0, 4.0),
        model.discount_bond_option_3args(option_type, 0.9, 1.0, 1.25, 4.0),
    ]
    check(actual, _CASES[case], case)


@pytest.mark.parametrize("name", _NAMES)
def test_caps_and_floors(name: str) -> None:
    model, other = _model(name), _curve(0.05)
    index = Euribor(Period(6, TimeUnit.Months), _curve(0.03))
    values: list[float] = []
    for cap_type in (CapFloorType.Cap, CapFloorType.Floor):
        for strike in (0.02, 0.035):
            cap = MakeCapFloor(cap_type, Period(5, TimeUnit.Years), index, strike).build()
            cap.set_pricing_engine(AnalyticCapFloorEngine(model, other))
            values.append(cap.npv())
    check(values, _CASES[f"{name} caps and floors"], name)
