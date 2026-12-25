"""MidPointCdsEngine and IntegralCdsEngine against C++ on the same swaps.

Probe source: migration-harness/cpp/probes/v143_pe_cdsengines/probe.cpp
Reference:    migration-harness/references/v143/pe/cdsengines.json
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.claim import Claim
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.integral_cds_engine import IntegralCdsEngine
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.termstructures.credit.interpolated_hazard_rate_curve import (
    InterpolatedHazardRateCurve,
)
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/pe/cdsengines")
_EVAL = Date.from_ymd(17, Month.June, 2026)


class _DecayingClaim(Claim):
    """A claim that depends on the default date."""

    def amount(self, default_date: Date, notional: float, recovery_rate: float) -> float:
        return notional * (1.0 - recovery_rate - 0.0001 * float(default_date - _EVAL))


def _engine(case: dict[str, Any]) -> MidPointCdsEngine | IntegralCdsEngine:
    dates = [_EVAL, *(_EVAL + n for n in (60, 200, 500, 1100, 2000, 4000))]
    discount = InterpolatedDiscountCurve(
        dates, [1.0, 0.996, 0.985, 0.955, 0.9, 0.81, 0.62], Actual365Fixed()
    )
    probability = InterpolatedHazardRateCurve(
        dates, [0.01, 0.012, 0.015, 0.02, 0.022, 0.03, 0.035], Actual365Fixed()
    )
    if case["engine"] == "midpoint":
        return MidPointCdsEngine(probability, 0.4, discount, case["include_settlement"])
    step = Period(case["step_length"], TimeUnit(case["step_unit"]))
    return IntegralCdsEngine(step, probability, 0.4, discount, case["include_settlement"])


def _build(case: dict[str, Any]) -> CreditDefaultSwap:
    schedule = Schedule.from_rule(
        Date(case["start"]), Date.from_ymd(20, Month.June, 2031), Period(3, TimeUnit.Months),
        WeekendsOnly(), BusinessDayConvention.Following, BusinessDayConvention.Unadjusted,
        DateGeneration.CDS, False,
    )
    side = ProtectionSide(case["side"])
    following = BusinessDayConvention.Following
    claim = _DecayingClaim() if case["claim"] == "decaying" else None
    last_dc = Actual360(include_last_day=True)
    if case["has_upfront"]:
        return CreditDefaultSwap.with_upfront(
            side, 10_000_000.0, 0.03, 0.01, schedule, following, Actual360(),
            case["settles_accrual"], case["pays_at_default_time"], Date(case["protection_start"]),
            Date(case["upfront_date"]), claim, last_dc,
        )
    return CreditDefaultSwap(
        side, 10_000_000.0, 0.01, schedule, following, Actual360(), case["settles_accrual"],
        case["pays_at_default_time"], Date(case["protection_start"]), claim, last_dc,
    )


@pytest.mark.parametrize("key", list(_REF))
def test_cds_engine_matches_cpp(key: str) -> None:
    case = _REF[key]
    ObservableSettings().evaluation_date = _EVAL
    cds = _build(case)
    cds.set_pricing_engine(_engine(case))
    if case["raises"]:
        # C++ writes "June 17th, 2026" where this port writes "2026-06-17".
        message = re.sub(r"[A-Z][a-z]+ \d+[a-z]+, \d{4}", "DATE", case["message"])
        with pytest.raises(
            LibraryException, match=re.escape(message).replace("DATE", r"\d{4}-\d{2}-\d{2}")
        ):
            cds.npv()
        return

    results: dict[str, Callable[[], float]] = {
        "npv": cds.npv,
        "fair_spread": cds.fair_spread,
        "fair_upfront": cds.fair_upfront,
        "coupon_leg_bps": cds.coupon_leg_bps,
        "coupon_leg_npv": cds.coupon_leg_npv,
        "default_leg_npv": cds.default_leg_npv,
        "upfront_npv": cds.upfront_npv,
        "upfront_bps": cds.upfront_bps,
        "accrual_rebate_npv": cds.accrual_rebate_npv,
    }
    for name, result in results.items():
        if case[name] is None:
            with pytest.raises(LibraryException, match="not available"):
                result()
        else:
            tolerance.tight(result(), case[name], reason=name)
