"""CDS helpers on many evaluation dates against C++: dates, implied quotes, swaps and bootstrapped curves.

The swap of a helper does not hear of the curve under construction, and keeps its value until the helper is asked for
its quote.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.credit_default_swap import PricingModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.default_probability_helpers import (
    CdsHelper,
    SpreadCdsHelper,
    UpfrontCdsHelper,
)
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import HazardRate, SurvivalProbability
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check

_CASES: list[dict[str, Any]] = load("java/termstructures/credit/cds/helpers")["cases"]


def _cases(kind: str) -> Any:
    selected = [c for c in _CASES if c["name"].startswith(kind + "/")]
    assert selected
    return pytest.mark.parametrize("case", selected, ids=lambda c: c["name"].partition("/")[2])


def test_every_case_is_read() -> None:
    kinds = Counter(c["name"].partition("/")[0] for c in _CASES)
    assert set(kinds) == {"dates", "quotes", "curves", "refused", "swap"}


def _flat_yield() -> FlatForward:
    return FlatForward.from_rate(None, 0.03, Actual365Fixed(), settlement_days=0, calendar=NullCalendar())


def _helper(
    t: dict[str, Any], tenor: Period, quote: float, running: float, discount: YieldTermStructure
) -> CdsHelper:
    calendar = TARGET() if t["target"] else WeekendsOnly()
    frequency = Frequency(t["coupons_per_year"])
    convention = BusinessDayConvention[t["convention"]]
    rule = DateGeneration[t["rule"]]
    start = None if t["start"] is None else Date(t["start"])
    last_period = Actual360(include_last_day=True) if t["last_day_included"] else None
    model = PricingModel.ISDA if t["isda"] else PricingModel.Midpoint
    trade = None if t["trade"] is None else Date(t["trade"])
    if t["upfront"]:
        return UpfrontCdsHelper(
            quote, running, tenor, t["settlement_days"], calendar, frequency, convention, rule, Actual360(), 0.4,
            discount, t["upfront_settlement_days"], t["settles_accrual"], t["pays_at_default_time"], start,
            last_period, t["rebates_accrual"], model, trade,
        )
    return SpreadCdsHelper(
        quote, tenor, t["settlement_days"], calendar, frequency, convention, rule, Actual360(), 0.4, discount,
        t["settles_accrual"], t["pays_at_default_time"], start, last_period, t["rebates_accrual"], model,
        trade,
    )


def _tenor(t: dict[str, Any]) -> Period:
    return Period(t["tenor_length"], TimeUnit.Months if t["tenor_in_months"] else TimeUnit.Years)


@_cases("dates")
def test_dates(case: dict[str, Any]) -> None:
    terms = case["inputs"]["terms"]
    discount = _flat_yield()

    def dates() -> list[int]:
        helper = _helper(terms, _tenor(terms), 0.01, 0.01, discount)
        return [helper.earliest_date().serial, helper.latest_date().serial]

    for today, expected in zip(case["inputs"]["days"], case["expected"], strict=True):
        ObservableSettings().evaluation_date = Date(today)
        if expected is None:
            with pytest.raises(LibraryException):
                dates()
        else:
            assert dates() == expected, Date(today)


@_cases("quotes")
def test_quotes(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    settings = ObservableSettings()
    settings.evaluation_date = Date(inputs["today"])
    settings.include_todays_cash_flows = inputs["include_todays_cash_flows"]
    start = inputs["discount_start"]
    discount = _flat_yield() if start is None else FlatForward.from_rate(Date(start), 0.03, Actual365Fixed())
    hazard = FlatHazardRate.with_settlement_days(0, NullCalendar(), SimpleQuote(0.025), Actual365Fixed())
    helper = _helper(inputs["terms"], _tenor(inputs["terms"]), inputs["quote"], inputs["running"], discount)
    helper.set_term_structure(hazard)
    for today, step in zip((inputs["today"], inputs["next"]), case["expected"], strict=True):
        settings.evaluation_date = Date(today)
        if "error" in step:
            with pytest.raises(LibraryException) as e:
                helper.implied_quote()
            assert str(e.value) == step["error"]
        else:
            tight(helper.implied_quote(), step["implied"], reason="implied")
            tight(helper.quote_error(), step["quote_error"], reason="quote error")
        assert settings.include_todays_cash_flows == step["include_todays_cash_flows"]
        swap = helper.swap()
        assert swap is not None
        coupons = swap.coupons()
        actual = {
            "earliest": helper.earliest_date().serial,
            "maturity": helper.maturity_date().serial,
            "latest_relevant": helper.latest_relevant_date().serial,
            "pillar": helper.pillar_date().serial,
            "latest": helper.latest_date().serial,
            "protection_start": swap.protection_start_date().serial,
            "protection_end": swap.protection_end_date().serial,
            "trade_date": swap.trade_date().serial,
            "upfront_date": swap.upfront_payment().date().serial,
            "coupons": len(coupons),
            "first_payment": coupons[0].date().serial,
            "last_payment": coupons[-1].date().serial,
        }
        assert actual == {name: step[name] for name in actual}
        tight(sum(c.amount() for c in coupons), step["total_coupons"], reason="coupons")
        compared = {*actual, "error", "implied", "quote_error", "include_todays_cash_flows", "total_coupons"}
        assert set(step) <= compared


class _Flag:
    up = False

    def update(self) -> None:
        self.up = True


@_cases("swap")
def test_notifications_of_the_swap(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(12, Month.February, 2026)
    terms, hazard_rate, rate = case["inputs"]["terms"], SimpleQuote(0.025), SimpleQuote(0.03)
    discount = FlatForward(None, rate, Actual365Fixed(), settlement_days=0, calendar=NullCalendar())
    helper = _helper(terms, _tenor(terms), 0.01, 0.01, discount)
    helper.set_term_structure(
        FlatHazardRate.with_settlement_days(0, NullCalendar(), hazard_rate, Actual365Fixed())
    )
    swap = helper.swap()
    assert swap is not None
    flag = _Flag()
    swap.register_with(flag)
    helper.implied_quote()
    actual: dict[str, object] = {"npv": swap.npv()}
    flag.up = False
    hazard_rate.set_value(0.026)
    actual |= {"curve_moves": flag.up, "npv_when_the_curve_has_moved": swap.npv()}
    helper.implied_quote()
    actual["npv_after_implied_quote"] = swap.npv()
    flag.up = False
    rate.set_value(0.031)
    actual |= {"discount_moves": flag.up, "npv_when_the_discount_curve_has_moved": swap.npv()}
    check(actual, case["expected"])


@_cases("refused")
def test_refused(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = Date(case["inputs"]["today"])
    terms = case["inputs"]["terms"]
    helper = _helper(terms, _tenor(terms), 0.01, 0.01, _flat_yield())
    with pytest.raises(LibraryException) as e:
        helper.set_term_structure(
            FlatHazardRate.with_settlement_days(0, NullCalendar(), SimpleQuote(0.025), Actual365Fixed())
        )
    assert str(e.value) == case["expected"]["message"]


@_cases("curves")
def test_curves(case: dict[str, Any]) -> None:
    """The second curve uses the helpers of the first one after the evaluation date moved."""
    inputs = case["inputs"]
    ObservableSettings().evaluation_date = Date(inputs["today"])
    discount = _flat_yield()
    helpers = [
        _helper(inputs["terms"], Period(n, TimeUnit.Years), quote, inputs["running"], discount)
        for n, quote in zip(inputs["years"], inputs["quotes"], strict=True)
    ]
    traits = HazardRate if case["name"].endswith("/hazard_rate") else SurvivalProbability
    for today, step in zip((inputs["today"], inputs["next"]), case["expected"], strict=True):
        ObservableSettings().evaluation_date = Date(today)
        curve = PiecewiseDefaultCurve(traits, Date(today), helpers, Actual365Fixed())
        assert [d.serial for d in curve.dates()] == step["dates"]
        for d, value, expected, survival in zip(
            curve.dates(), curve.data(), step["data"], step["survival"], strict=True
        ):
            tight(value, expected, reason=f"data {d}")
            tight(curve.survival_probability(d), survival, reason=f"survival {d}")
