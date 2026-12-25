"""When a CreditDefaultSwap counts as expired, and what it returns then.

Probe source: migration-harness/cpp/probes/v143_inst_cdsexpiry/probe.cpp
Reference:    migration-harness/references/v143/inst/cdsexpiry.json
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/inst/cdsexpiry")


@pytest.mark.parametrize("key", list(_REF))
def test_expiry_follows_the_evaluation_date(key: str) -> None:
    case = _REF[key]
    settings = ObservableSettings()
    settings.evaluation_date = Date(case["eval_date"])
    settings.include_reference_date_events = case["include_reference_date_events"]
    settings.include_todays_cash_flows = case["include_todays_cash_flows"]

    start = Date.from_ymd(20, Month.March, 2024)
    schedule = Schedule.from_rule(
        start, Date.from_ymd(20, Month.June, 2026), Period(3, TimeUnit.Months), WeekendsOnly(),
        BusinessDayConvention.Following, BusinessDayConvention.Unadjusted, DateGeneration.CDS, False,
    )
    cds = CreditDefaultSwap(
        ProtectionSide.Buyer, 10_000_000.0, 0.01, schedule, BusinessDayConvention.Following,
        Actual360(), protection_start=start,
        last_period_day_counter=Actual360(include_last_day=True),
    )
    reference_date = WeekendsOnly().adjust(Date(case["eval_date"]))
    cds.set_pricing_engine(
        MidPointCdsEngine(
            FlatHazardRate.from_rate(reference_date, 0.02, Actual365Fixed()),
            0.4,
            FlatForward.from_rate(reference_date, 0.03, Actual365Fixed()),
        )
    )

    assert cds.is_expired() == case["is_expired"]
    results: dict[str, Callable[[], float]] = {
        "npv": cds.npv,
        "fair_spread": cds.fair_spread,
        "coupon_leg_npv": cds.coupon_leg_npv,
        "coupon_leg_bps": cds.coupon_leg_bps,
        "default_leg_npv": cds.default_leg_npv,
        "upfront_npv": cds.upfront_npv,
    }
    for name, result in results.items():
        if case[name] is None:
            with pytest.raises(LibraryException):
                result()
        else:
            tolerance.tight(result(), case[name])
