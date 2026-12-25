"""Swaptions under the G2 model.

Reference: ``migration-harness/cpp/probes/java/pricingengines/swaption/g2_swaption_engine_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType, Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.g2_swaption_engine import G2SwaptionEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/pricingengines/swaption/g2/swaption/engine")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.mark.parametrize("case", _CASES, ids=lambda c: "-".join(str(v) for v in c["inputs"].values()))
def test_swaption(case: dict[str, Any]) -> None:
    given, expected = case["inputs"], case["expected"]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    try:
        cal = TARGET()
        curve = FlatForward.from_rate(_TODAY, 0.031, Actual365Fixed())
        expiry = cal.advance(_TODAY, 2, TimeUnit.Years)
        start = cal.advance(expiry, 2, TimeUnit.Days)

        def schedule(tenor: Period) -> Schedule:
            following = BusinessDayConvention.ModifiedFollowing
            end = start + Period(5, TimeUnit.Years)
            return Schedule.from_rule(
                start, end, tenor, cal, following, following, DateGeneration.Forward, False
            )

        swap = VanillaSwap(
            SwapType(given["type"]),
            100.0,
            schedule(Period(1, TimeUnit.Years)),
            given["strike"],
            Thirty360(Convention.BondBasis),
            schedule(Period(6, TimeUnit.Months)),
            Euribor.six_months(FlatForward.from_rate(_TODAY, 0.035, Actual365Fixed())),
            given["spread"],
            Actual365Fixed(),
        )
        settlement = (
            (SettlementType.Cash, SettlementMethod.ParYieldCurve)
            if given["cash"]
            else (SettlementType.Physical, SettlementMethod.PhysicalOTC)
        )
        swaption = Swaption(swap, EuropeanExercise(expiry), *settlement)
        model = G2(curve, 0.05, 0.008, 0.2, 0.01, -0.6)
        swaption.set_pricing_engine(G2SwaptionEngine(model, 5.0, given["intervals"]))
        if isinstance(expected, str):
            with pytest.raises(LibraryException) as error:
                swaption.npv()
            assert str(error.value) == expected
        else:
            tight(swaption.npv(), expected)
    finally:
        settings.evaluation_date = before


def test_model_is_needed() -> None:
    engine = G2SwaptionEngine(None, 5.0, 16)
    with pytest.raises(LibraryException, match=r"^no model specified$"):
        engine.calculate()
