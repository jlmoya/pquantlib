"""The analytic cap engine where a coupon is paid on, just before or just after the reference date."""

from __future__ import annotations

import math

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.cap_floor import Cap, CapFloorType, Collar, Floor
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.onefactor.vasicek import Vasicek
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.capfloor.analytic_capfloor_engine import AnalyticCapFloorEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def test_matches_cpp(subtests: pytest.Subtests) -> None:
    settings = ObservableSettings()
    for case in load("v143/pe/analyticcapfloor")["cases"]:
        settings.evaluation_date = Date(case["evaluation_date"])
        settings.include_reference_date_events = case["include_reference_date_events"]
        settings.include_todays_cash_flows = case["include_todays_cash_flows"]
        curve = FlatForward.from_rate(Date(case["reference_date"]), 0.031, Actual365Fixed())
        index = Euribor(Period(6, TimeUnit.Months), curve)
        index.clear_fixings()
        index.add_fixing(Date.from_ymd(16, Month.January, 2024), 0.039)
        index.add_fixing(Date.from_ymd(16, Month.July, 2024), 0.022)
        leg = (
            MakeCapFloor(CapFloorType.Cap, Period(2, TimeUnit.Years), index, 0.03)
            .with_effective_date(Date.from_ymd(18, Month.January, 2024), False)
            .build()
            .floating_leg()
        )
        engines = {
            "hull_white": AnalyticCapFloorEngine(HullWhite(curve, 0.1, 0.01)),
            "vasicek": AnalyticCapFloorEngine(Vasicek(0.03, 0.1, 0.035, 0.01), curve),
        }
        values: dict[str, float] = {}
        for model, engine in engines.items():
            for kind, instrument in (
                ("cap", Cap(leg, [0.03])),
                ("floor", Floor(leg, [0.041])),
                ("collar", Collar(leg, [0.03], [0.025])),
            ):
                instrument.set_pricing_engine(engine)
                values[f"{model}_{kind}"] = instrument.npv()
        inputs = {k: v for k, v in case.items() if k != "values"}
        assert values.keys() == case["values"].keys()
        for name, expected in case["values"].items():
            with subtests.test(f"{inputs}: {name}"):
                if expected > 1e30:
                    # a coupon paid before the evaluation date has no rate: Null<Rate>, a huge number, in C++
                    assert math.isnan(values[name])
                else:
                    tight(values[name], expected)
