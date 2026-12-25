"""Swaptions and calibration helpers on a Hull-White tree against C++.

Reference: migration-harness/references/v143/pe/treeswaption.json
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.tree_swap_engine import TreeVanillaSwapEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit

_REFS: dict[str, list[dict[str, Any]]] = load("v143/pe/treeswaption")
_TODAY = Date.from_ymd(16, Month.February, 2027)
_YEARS = TimeUnit.Years


def _market() -> tuple[InterpolatedZeroCurve, Euribor6M]:
    ObservableSettings().evaluation_date = _TODAY
    curve = InterpolatedZeroCurve(
        [_TODAY, _TODAY + Period(3, _YEARS), _TODAY + Period(20, _YEARS)], [0.02, 0.03, 0.04], Actual365Fixed()
    )
    index = Euribor6M(curve)
    index.add_fixing(Date.from_ymd(6, Month.August, 2026), 0.021)
    index.add_fixing(Date.from_ymd(14, Month.August, 2026), 0.022)
    index.add_fixing(Date.from_ymd(18, Month.November, 2026), 0.023)
    return curve, index


def _swap(
    swap_type: SwapType, start: Date, spread: float, convention: BusinessDayConvention, index: Euribor6M
) -> VanillaSwap:
    def schedule(tenor: Period) -> Schedule:
        return Schedule.from_rule(
            start, start + Period(4, _YEARS), tenor, TARGET(), convention, convention, DateGeneration.Forward, False
        )

    return VanillaSwap(
        swap_type, 1000.0, schedule(Period(1, _YEARS)), 0.035, Thirty360(Convention.BondBasis),
        schedule(Period(6, TimeUnit.Months)), index, spread, Actual360(), BusinessDayConvention.ModifiedFollowing,
    )


@pytest.mark.parametrize("block", _REFS["helpers"])
def test_calibration_helpers(block: dict[str, Any]) -> None:
    curve, index = _market()
    model = HullWhite(curve, block["a"], block["sigma"])
    helpers = [
        SwaptionHelper(
            Period(i, _YEARS), Period(6 - i, _YEARS), SimpleQuote(0.20 - 0.01 * i), index, Period(1, _YEARS),
            index.day_counter(), index.day_counter(), curve,
        )
        for i in range(1, 6)
    ]
    times: list[float] = []
    for helper in helpers:
        helper.add_times_to(times)
    assert times == block["times"]
    grid = TimeGrid.with_mandatory_and_steps(times, 30)
    assert list(grid.times) == block["grid"]

    steps = TreeSwaptionEngine(model, 50, curve)
    on_grid = TreeSwaptionEngine(model, grid)
    for helper, expected in zip(helpers, block["values"], strict=True):
        tight(helper.market_value(), expected["market"])
        helper.set_pricing_engine(steps)
        tight(helper.model_value(), expected["steps"])
        tight(helper.calibration_error(), expected["error"])
        helper.set_pricing_engine(on_grid)
        tight(helper.model_value(), expected["grid"])

    # an engine built on a grid follows the model
    model.set_params(np.array([block["a"] * 1.5, block["sigma"] * 0.8]))
    for helper, value in zip(helpers, block["grid_after_model_moved"], strict=True):
        helper.set_pricing_engine(on_grid)
        tight(helper.model_value(), value)


@pytest.mark.parametrize("style", ["european", "bermudan", "american"])
def test_swaptions(style: str) -> None:
    """Exercise dates near a coupon date move that date; those of a started swap leave its past coupons out."""
    curve, index = _market()
    engine = TreeSwaptionEngine(HullWhite(curve, 0.05, 0.01), 40)
    for case in _REFS["swaptions"]:
        if case["style"] != style:
            continue
        convention = (
            BusinessDayConvention.Unadjusted if case["unadjusted"] else BusinessDayConvention.ModifiedFollowing
        )
        swap = _swap(
            SwapType.Payer if case["payer"] else SwapType.Receiver, Date(case["start"]), case["spread"], convention,
            index,
        )
        dates = [Date(d) for d in case["exercises"]]
        if style == "european":
            exercise = EuropeanExercise(dates[0])
        elif style == "bermudan":
            exercise = BermudanExercise(dates)
        else:
            exercise = AmericanExercise(dates[0], dates[1])
        swaption = Swaption(swap, exercise)
        swaption.set_pricing_engine(engine)
        tight(swaption.npv(), case["value"], reason=str(case))


@pytest.mark.parametrize("case", _REFS["paid_today"], ids=lambda c: str(c["include_todays_cash_flows"]))
def test_coupons_paid_today(case: dict[str, Any]) -> None:
    """A coupon that is paid today counts only when the settings say so."""
    curve, index = _market()
    target = TARGET()
    days = TimeUnit.Days
    index.add_fixing(target.advance(Date.from_ymd(17, Month.August, 2026), -2, days), 0.022, force_overwrite=True)
    index.add_fixing(target.advance(_TODAY, -2, days), 0.024)
    ObservableSettings().include_todays_cash_flows = None if case["include_todays_cash_flows"] == "unset" else case["include_todays_cash_flows"] == "true"
    model = HullWhite(curve, 0.05, 0.01)
    swap = _swap(
        SwapType.Payer, Date.from_ymd(16, Month.February, 2026), 0.0, BusinessDayConvention.ModifiedFollowing, index
    )
    swap.set_pricing_engine(TreeVanillaSwapEngine(model, 40))
    tight(swap.npv(), case["swap"])
    swaption = Swaption(swap, EuropeanExercise(Date.from_ymd(16, Month.August, 2027)))
    swaption.set_pricing_engine(TreeSwaptionEngine(model, 40))
    tight(swaption.npv(), case["swaption"])
