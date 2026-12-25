"""SpreadCdsHelper and UpfrontCdsHelper against C++.

Covers every date generation rule with both pricing models, the evaluation date
moving after construction, and curves bootstrapped on the helpers.

Probe source: migration-harness/cpp/probes/v143_ts_cdshelper/probe.cpp
Reference:    migration-harness/references/v143/ts/cdshelper.json
"""

from __future__ import annotations

import re
from typing import Any, cast

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.credit_default_swap import PricingModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.credit.default_probability_helpers import (
    SpreadCdsHelper,
    UpfrontCdsHelper,
)
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import HazardRate, SurvivalProbability
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/ts/cdshelper")
_CURVES = [key for key in _REF if key.startswith("curve_")]
_HELPERS = [key for key in _REF if not key.startswith("curve_")]


def _helper(
    case: dict[str, Any], quote: float, tenor: Period, discount: FlatForward
) -> SpreadCdsHelper | UpfrontCdsHelper:
    # A plain int, so that an unknown model can be passed as in C++.
    model = cast("PricingModel", case["model"])
    rule = DateGeneration(case["rule"])
    settles = case.get("settles_accrual", True)
    pays_at_default = case.get("pays_at_default_time", True)
    rebates = case.get("rebates_accrual", True)
    start = Date(case.get("start", 0))
    last = Actual360(include_last_day=True) if case.get("last_period_day_counter") else None
    if case["kind"] == "spread":
        return SpreadCdsHelper(
            quote, tenor, case["settlement_days"], WeekendsOnly(), Frequency.Quarterly,
            BusinessDayConvention.Following, rule, Actual360(), 0.4, discount, settles,
            pays_at_default, start, last, rebates, model,
        )
    return UpfrontCdsHelper(
        quote, 0.01, tenor, case["settlement_days"], WeekendsOnly(), Frequency.Quarterly,
        BusinessDayConvention.Following, rule, Actual360(), 0.4, discount,
        case.get("upfront_settlement_days", 3), settles, pays_at_default, start, last, rebates,
        model,
    )


def _check(case: dict[str, Any]) -> None:
    settings = ObservableSettings()
    pricing_date = Date(case["moved_to"] or case["eval_date"])
    helper = _helper(
        case, 0.01, Period(case["tenor_months"], TimeUnit.Months),
        FlatForward.from_rate(pricing_date, 0.03, Actual365Fixed()),
    )
    helper.set_term_structure(FlatHazardRate.from_rate(pricing_date, 0.02, Actual365Fixed()))
    if case["moved_to"]:
        settings.evaluation_date = pricing_date
    swap = helper.swap()
    assert swap is not None
    if "earliest_date" in case:
        actual = {
            "earliest_date": helper.earliest_date().serial,
            "latest_date": helper.latest_date().serial,
            "pillar_date": helper.pillar_date().serial,
            "maturity_date": helper.maturity_date().serial,
            "latest_relevant_date": helper.latest_relevant_date().serial,
            "trade_date": swap.trade_date().serial,
            "protection_start": swap.protection_start_date().serial,
            "protection_end": swap.protection_end_date().serial,
            "upfront_date": swap.upfront_payment().date().serial,
            "coupons": len(swap.coupons()),
            "running_spread": swap.running_spread(),
            "coupon_dates": [cf.date().serial for cf in swap.coupons()],
        }
        assert actual == {name: case[name] for name in actual}
    tolerance.tight(helper.implied_quote(), case["implied_quote"], reason="implied_quote")
    tolerance.tight(helper.quote_error(), case["quote_error"], reason="quote_error")
    assert settings.include_todays_cash_flows == case["setting_after"]


@pytest.mark.parametrize("key", _HELPERS)
def test_cds_helper_matches_cpp(key: str) -> None:
    case = _REF[key]
    settings = ObservableSettings()
    settings.evaluation_date = Date(case["eval_date"])
    settings.include_todays_cash_flows = case["include_todays_cash_flows"]
    if case["message"] is None:
        _check(case)
    else:
        with pytest.raises(LibraryException, match=re.escape(case["message"])):
            _check(case)


@pytest.mark.parametrize("key", _CURVES)
def test_curve_bootstrapped_on_cds_helpers_matches_cpp(key: str) -> None:
    case = _REF[key]
    eval_date = Date(case["eval_date"])
    ObservableSettings().evaluation_date = eval_date
    discount = FlatForward.from_rate(eval_date, 0.03, Actual365Fixed())
    tenors = [
        Period(6, TimeUnit.Months), *(Period(n, TimeUnit.Years) for n in (1, 3, 5, 10)),
    ]
    helpers = [
        _helper(case, quote, tenor, discount)
        for quote, tenor in zip(case["quotes"], tenors, strict=True)
    ]
    traits = HazardRate if key.startswith("curve_hazard") else SurvivalProbability
    curve = PiecewiseDefaultCurve(traits, eval_date, helpers, Actual365Fixed())
    nodes = curve.nodes()
    assert [d.serial for d, _ in nodes] == [d for d, _ in case["nodes"]]
    for (_, actual), (d, expected) in zip(nodes, case["nodes"], strict=True):
        tolerance.tight(actual, expected, reason=f"node {d}")
    for i, expected in enumerate(case["survival"]):
        tolerance.tight(curve.survival_probability(0.5 * i), expected, reason=f"t = {0.5 * i}")
