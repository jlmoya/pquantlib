"""JamshidianSwaptionEngine with a Hull-White model against C++."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor, Euribor6M
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF_PATH = (
    Path(__file__).resolve().parents[4] / "migration-harness/references/cluster/l4e.json"
)


@pytest.fixture(scope="module")
def cluster_refs() -> dict[str, dict[str, float]]:
    return json.loads(_REF_PATH.read_text())


# --- Build the same 5y10y swaption as the C++ probe ---


def _five_by_ten_receiver_swaption(curve: FlatForward) -> Swaption:
    eval_date = Date.from_ymd(17, Month.January, 2024)
    cal = TARGET()
    settle = cal.advance(eval_date, 5, TimeUnit.Years)
    end = cal.advance(settle, 10, TimeUnit.Years)
    idx = Euribor(Period(3, TimeUnit.Months), curve)
    fixed_sched = Schedule.from_rule(
        settle, end, Period(6, TimeUnit.Months), cal,
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Backward, False,
    )
    float_sched = Schedule.from_rule(
        settle, end, Period(3, TimeUnit.Months), cal,
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Backward, False,
    )
    swap = VanillaSwap(
        SwapType.Receiver, 1_000_000.0,
        fixed_sched, 0.03, Thirty360(Convention.BondBasis),
        float_sched, idx, 0.0, idx.day_counter(),
    )
    swap.set_pricing_engine(DiscountingSwapEngine(curve))
    exercise = EuropeanExercise(settle)
    return Swaption(swap, exercise)


def test_jamshidian_swaption_npv_matches_probe(
    cluster_refs: dict[str, dict[str, float]],
) -> None:
    expected = cluster_refs["jamshidian_swaption_5y10y"]
    eval_date = Date.from_ymd(17, Month.January, 2024)
    ObservableSettings().evaluation_date = eval_date
    curve = FlatForward.from_rate(
        eval_date, 0.05, Actual360(), Compounding.Continuous, Frequency.Annual
    )
    swaption = _five_by_ten_receiver_swaption(curve)
    hw = HullWhite(curve, expected["hw_a"], expected["hw_sigma"])
    swaption.set_pricing_engine(JamshidianSwaptionEngine(hw))
    tolerance.tight(swaption.npv(), expected["npv"])


def test_jamshidian_engine_follows_the_model() -> None:
    """The engine prices each swaption anew when the model's parameters change."""
    blocks: list[dict[str, Any]] = load("v143/pe/treeswaption")["helpers"]
    today = Date.from_ymd(16, Month.February, 2027)
    ObservableSettings().evaluation_date = today
    years = TimeUnit.Years
    curve = InterpolatedZeroCurve(
        [today, today + Period(3, years), today + Period(20, years)], [0.02, 0.03, 0.04], Actual365Fixed()
    )
    index = Euribor6M(curve)
    model = HullWhite(curve, 0.2, 0.02)
    engine = JamshidianSwaptionEngine(model)
    swaptions: list[Swaption] = []
    for i in range(1, 6):
        helper = SwaptionHelper(
            Period(i, years), Period(6 - i, years), SimpleQuote(0.2), index, Period(1, years),
            index.day_counter(), index.day_counter(), curve,
        )
        swaptions.append(helper.swaption())
        swaptions[-1].set_pricing_engine(engine)
    for block in blocks:
        model.set_params(np.array([block["a"], block["sigma"]]))
        for swaption, expected in zip(swaptions, block["values"], strict=True):
            tolerance.tight(swaption.npv(), expected["jamshidian"])
