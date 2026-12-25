"""Discount bonds, bond options and swaptions of the extended Cox-Ingersoll-Ross model against C++."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.models.shortrate.onefactor.extended_cox_ingersoll_ross import ExtendedCoxIngersollRoss
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/model/shortrate/extended/cir/options")["cases"]
_TODAY = Date.from_ymd(15, Month.February, 2027)


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_options_and_swaptions(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    p = case["inputs"]
    curve = InterpolatedZeroCurve(
        [_TODAY, _TODAY + Period(20, TimeUnit.Years)], [p["z1"], p["z2"]], Actual365Fixed()
    )
    model = ExtendedCoxIngersollRoss(curve, p["theta"], p["k"], p["sigma"], p["x0"])

    for o in case["expected"].get("options", []):
        t, s, strike = o["t"], o["s"], o["strike"]
        tight(model.discount_bond(t, s, 0.03), o["bond"])
        tight(model.discount_bond_option(OptionType.Call, strike, t, s), o["call"])
        tight(model.discount_bond_option(OptionType.Put, strike, t, s), o["put"])

    index = Euribor6M(curve)
    for s in case["expected"].get("swaptions", []):
        helper = SwaptionHelper(
            Period(s["start"], TimeUnit.Years),
            Period(s["length"], TimeUnit.Years),
            SimpleQuote(0.20),
            index,
            Period(1, TimeUnit.Years),
            Thirty360(Convention.BondBasis),
            Actual360(),
            curve,
        )
        helper.set_pricing_engine(JamshidianSwaptionEngine(model))
        tight(helper.model_value(), s["value"])
