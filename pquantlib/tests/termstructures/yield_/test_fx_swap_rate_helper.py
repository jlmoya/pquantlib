"""Tests for FxSwapRateHelper."""

from __future__ import annotations

import weakref
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.fx_swap_rate_helper import FxSwapRateHelper
from pquantlib.testing import reference_reader
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.indexes._mock_curves import FlatForwardMock


@pytest.fixture(scope="module")
def ref() -> dict[str, Any]:
    return reference_reader.load("cluster/l2c")


def test_fx_swap_rate_helper_implied_quote(ref: dict[str, Any]) -> None:
    eval_date = Date.from_ymd(17, Month.January, 2024)
    coll = FlatForwardMock(eval_date, 0.03, Actual365Fixed())
    ts = FlatForwardMock(eval_date, 0.05, Actual365Fixed())
    helper = FxSwapRateHelper(
        SimpleQuote(0.01),
        SimpleQuote(1.10),
        Period(3, TimeUnit.Months),
        2,
        TARGET(),
        BusinessDayConvention.ModifiedFollowing,
        False,
        is_fx_base_currency_collateral_currency=True,
        collateral_curve=coll,
        evaluation_date=eval_date,
    )
    helper.set_term_structure(ts)
    expected = ref["fx_swap_rate_helper"]
    assert helper.earliest_date().serial == expected["earliest_serial"]
    assert helper.latest_date().serial == expected["latest_serial"]
    tight(helper.implied_quote(), float(expected["implied_quote"]))


def test_fx_swap_rate_helper_inspectors() -> None:
    eval_date = Date.from_ymd(17, Month.January, 2024)
    coll = FlatForwardMock(eval_date, 0.03, Actual365Fixed())
    helper = FxSwapRateHelper(
        SimpleQuote(0.01),
        SimpleQuote(1.10),
        Period(3, TimeUnit.Months),
        2,
        TARGET(),
        BusinessDayConvention.ModifiedFollowing,
        False,
        is_fx_base_currency_collateral_currency=True,
        collateral_curve=coll,
        evaluation_date=eval_date,
    )
    assert helper.spot() == 1.10
    assert helper.tenor() == Period(3, TimeUnit.Months)
    assert helper.fixing_days() == 2
    assert helper.business_day_convention() == BusinessDayConvention.ModifiedFollowing
    assert helper.end_of_month() is False
    assert helper.is_fx_base_currency_collateral_currency() is True
    assert helper.trading_calendar() is None


def test_dated_fx_swap_rejects_empty_collateral_before_first_assignment() -> None:
    today = Date.from_ymd(29, Month.January, 2025)
    ObservableSettings().evaluation_date = today
    collateral = RelinkableYieldTermStructure()
    helper = FxSwapRateHelper.from_dates(0.0, SimpleQuote(1.2), today + 7, today + 365, True, collateral)
    discount = FlatForward(today, 0.03, Actual365Fixed())
    with pytest.raises(LibraryException, match=r"^empty Handle cannot be dereferenced$"):
        helper.set_term_structure(discount)
    collateral.link_to(FlatForward(today, 0.06, Actual365Fixed()))
    with pytest.raises(LibraryException, match=r"^term structure not set$"):
        helper.implied_quote()
    helper.set_term_structure(discount)
    tight(helper.implied_quote(), -0.034795160731920571)
    collateral.link_to(FlatForward(today, 0.02, Actual365Fixed()))
    tight(helper.implied_quote(), 0.011827772887827414)


def test_dated_fx_swap_relinks_discount_before_checking_collateral() -> None:
    today = Date.from_ymd(29, Month.January, 2025)
    ObservableSettings().evaluation_date = today
    collateral = RelinkableYieldTermStructure(FlatForward(today, 0.06, Actual365Fixed()))
    original = weakref.ref(collateral.current_link())
    helper = FxSwapRateHelper.from_dates(0.0, SimpleQuote(1.2), today + 7, today + 365, True, collateral)
    discount = FlatForward(today, 0.03, Actual365Fixed())
    helper.set_term_structure(discount)
    collateral.reset()
    with pytest.raises(LibraryException, match=r"^collateral term structure not set$"):
        helper.implied_quote()
    replacement = FlatForward(today, 0.08, Actual365Fixed())
    with pytest.raises(LibraryException, match=r"^empty Handle cannot be dereferenced$"):
        helper.set_term_structure(replacement)
    collateral.link_to(FlatForward(today, 0.02, Actual365Fixed()))
    tight(helper.implied_quote(), 0.072738491925615545)
    assert original() is not None
    helper.set_term_structure(discount)
    assert original() is None
    tight(helper.implied_quote(), 0.011827772887827414)
