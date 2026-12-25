"""Dates and implied quotes of AssetSwapHelper against C++, before and after the evaluation date moves."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.credit.risky_asset_swap import AssetSwapHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = load("java/experimental/credit/asset/swap/helper")


@pytest.mark.parametrize("case", _REF["cases"], ids=lambda c: c["name"])
def test_helper_follows_the_evaluation_date(case: dict[str, Any]) -> None:
    inputs, expected = case["inputs"], case["expected"]
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.January, 2026)
    discounts = FlatForward(None, SimpleQuote(0.04), Actual365Fixed(), settlement_days=0, calendar=TARGET())
    helper = AssetSwapHelper(
        SimpleQuote(0.005),
        Period(inputs["years"], TimeUnit.Years),
        2,
        TARGET(),
        Period(6, TimeUnit.Months),
        BusinessDayConvention.ModifiedFollowing,
        Actual360(),
        Period(3, TimeUnit.Months),
        BusinessDayConvention.ModifiedFollowing,
        Actual360(),
        inputs["recovery"],
        discounts,
    )
    defaults = FlatHazardRate.with_settlement_days(0, TARGET(), SimpleQuote(inputs["hazard"]), Actual365Fixed())
    helper.set_term_structure(defaults)
    assert helper.earliest_date().serial_number() == expected["earliest"]
    assert helper.latest_date().serial_number() == expected["latest"]
    tight(helper.implied_quote(), expected["quote"])

    ObservableSettings().evaluation_date = Date.from_ymd(27, Month.February, 2026)
    assert helper.earliest_date().serial_number() == expected["laterEarliest"]
    assert helper.latest_date().serial_number() == expected["laterLatest"]
    tight(helper.implied_quote(), expected["laterQuote"])
