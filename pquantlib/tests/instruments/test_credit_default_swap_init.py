"""What CreditDefaultSwap derives from its constructor arguments.

Probe source: migration-harness/cpp/probes/v143_inst_cdsinit/probe.cpp
Reference:    migration-harness/references/v143/inst/cdsinit.json
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.weekends_only import WeekendsOnly
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/inst/cdsinit")
_FOLLOWING = BusinessDayConvention.Following


def _schedule(case: dict[str, Any]) -> Schedule:
    if case["rule"] == "none":
        return Schedule(
            [Date(d) for d in case["schedule"]], calendar=WeekendsOnly(), convention=_FOLLOWING
        )
    schedule = Schedule.from_rule(
        Date.from_ymd(17, Month.June, 2026),
        Date.from_ymd(20, Month.June, 2028),
        Period(3, TimeUnit.Months),
        WeekendsOnly(),
        _FOLLOWING,
        BusinessDayConvention.Unadjusted,
        DateGeneration[case["rule"]],
        False,
    )
    assert [d.serial_number() for d in schedule.dates] == case["schedule"]
    return schedule


def _build(case: dict[str, Any]) -> CreditDefaultSwap:
    schedule = _schedule(case)
    if case["ctor"] == "running":
        return CreditDefaultSwap(
            ProtectionSide.Buyer, 10_000_000.0, 0.01, schedule, _FOLLOWING, Actual360(),
            protection_start=Date(case["in_protection_start"]),
            last_period_day_counter=Actual360(include_last_day=True),
            rebates_accrual=case["in_rebates_accrual"],
            trade_date=Date(case["in_trade_date"]),
            cash_settlement_days=case["in_cash_settlement_days"],
        )
    return CreditDefaultSwap.with_upfront(
        ProtectionSide.Buyer, 10_000_000.0, 0.02, 0.01, schedule, _FOLLOWING, Actual360(),
        protection_start=Date(case["in_protection_start"]),
        upfront_date=Date(case["in_upfront_date"]),
        last_period_day_counter=Actual360(include_last_day=True),
        rebates_accrual=case["in_rebates_accrual"],
        trade_date=Date(case["in_trade_date"]),
        cash_settlement_days=case["in_cash_settlement_days"],
    )


@pytest.mark.parametrize("key", list(_REF))
def test_init_matches_cpp(key: str) -> None:
    case = _REF[key]
    if case["raises"]:
        with pytest.raises(LibraryException, match=re.escape(case["message"])):
            _build(case)
        return

    cds = _build(case)
    assert cds.protection_start_date().serial_number() == case["protection_start"]
    assert cds.protection_end_date().serial_number() == case["protection_end"]
    assert cds.trade_date().serial_number() == case["trade_date"]
    assert cds.upfront_payment().date().serial_number() == case["upfront_date"]
    tolerance.tight(cds.upfront_payment().amount(), case["upfront_amount"])
    assert cds.rebates_accrual() == case["rebates_accrual"]
    rebate = cds.accrual_rebate()
    if case["rebates_accrual"]:
        assert rebate is not None
        assert rebate.date().serial_number() == case["rebate_date"]
        tolerance.tight(rebate.amount(), case["rebate_amount"])
    else:
        assert rebate is None
    assert len(cds.coupons()) == case["n_coupons"]
    tolerance.tight(cds.coupons()[-1].amount(), case["last_coupon_amount"])
