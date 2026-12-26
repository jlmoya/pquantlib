"""Amounts of floating-rate coupons against C++ v1.44.1, to the last bit.

Reference: ``migration-harness/cpp/probes/java/cashflows/floating_amounts_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import exact
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/cashflows/floating/amounts")["cases"]
_TODAY = Date.from_ymd(30, Month.April, 2014)


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


@pytest.mark.parametrize("case", _CASES, ids=[case["name"] for case in _CASES])
def test_amounts(case: dict[str, Any]) -> None:
    curve = FlatForward(_TODAY, 0.025, Actual365Fixed())
    schedule = Schedule.from_rule(
        Date.from_ymd(5, Month.May, 2014),
        Date.from_ymd(5, Month.May, 2022),
        Period(6, TimeUnit.Months),
        TARGET(),
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Forward,
        False,
    )
    leg = (
        IborLeg(schedule, Euribor.six_months(curve))
        .with_notionals(case["inputs"]["nominal"])
        .with_payment_day_counter(Actual360())
        .with_spreads(0.00137)
        .with_gearings(1.7)
        .build()
    )
    expected = case["expected"]
    for coupon, amount, accrued in zip(leg, expected["amounts"], expected["accrued"], strict=True):
        assert isinstance(coupon, FloatingRateCoupon)
        exact(coupon.amount(), amount)
        exact(coupon.accrued_amount(coupon.accrual_start_date() + 71), accrued)
    exact(CashFlows.npv_curve(leg, curve, include_settlement_date_flows=False), expected["npv"])
