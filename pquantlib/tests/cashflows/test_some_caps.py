"""Legs with caps and floors for some of their coupons only.

Reference: ``migration-harness/cpp/probes/java/cashflows/some_caps_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCoupon, CappedFlooredOvernightIndexedCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cms_coupon import CmsLeg
from pquantlib.cashflows.cpi_coupon import CPILeg
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/cashflows/some/caps")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_SCHEDULE = Schedule(
    [
        Date.from_ymd(21, Month.September, 2015),
        Date.from_ymd(21, Month.March, 2016),
        Date.from_ymd(21, Month.September, 2016),
        Date.from_ymd(21, Month.March, 2017),
        Date.from_ymd(21, Month.September, 2017),
    ]
)
_CAPS, _FLOORS = [None, 0.03, None, 0.04], [0.01, None, None, 0.02]
_GEARINGS, _SPREADS = [0.0, 0.0, 1.0, 0.0], [0.005, 0.05, 0.0, 0.03]


def _describe(leg: Sequence[CashFlow]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for flow in leg:
        if isinstance(flow, CappedFlooredCoupon | CappedFlooredOvernightIndexedCoupon):
            rows.append({"kind": "capped", "cap": flow.cap(), "floor": flow.floor()})
        elif isinstance(flow, FixedRateCoupon):
            rows.append({"kind": "fixed", "rate": flow.rate()})
        else:
            rows.append({"kind": "plain"})
    return rows


def _leg(name: str) -> IborLeg | CmsLeg | OvernightLeg:
    curve = FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed())
    legs: dict[str, Callable[[], IborLeg | CmsLeg | OvernightLeg]] = {
        "Ibor leg": lambda: IborLeg(_SCHEDULE, Euribor6M(curve)),
        "CMS leg": lambda: CmsLeg(_SCHEDULE, EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), curve)),
        "overnight leg": lambda: OvernightLeg(_SCHEDULE, Sofr(curve)),
    }
    return legs[name]().with_notionals(100.0).with_payment_day_counter(Actual365Fixed())


@pytest.mark.parametrize("name", ["Ibor leg", "CMS leg", "overnight leg"])
def test_a_floating_leg_with_some_caps_and_floors(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    assert _describe(_leg(name).with_caps(_CAPS).with_floors(_FLOORS).build()) == _CASES[name]
    zero = _leg(name).with_gearings(_GEARINGS).with_spreads(_SPREADS).with_caps(_CAPS).with_floors(_FLOORS)
    assert _describe(zero.build()) == _CASES[f"{name}, gearings of zero"]
    assert _describe(_leg(name).with_caps([None]).with_floors([None]).build()) == _CASES[f"{name}, no cap for any"]


def _cpi(rates: list[float]) -> CPILeg:
    return (
        CPILeg(_SCHEDULE, UKRPI(), 200.0, Period(3, TimeUnit.Months))
        .with_notionals(100.0)
        .with_payment_day_counter(Actual365Fixed())
        .with_payment_calendar(NullCalendar())
        .with_fixed_rates(rates)
    )


def test_an_inflation_leg_with_some_caps_and_floors() -> None:
    ObservableSettings().evaluation_date = _TODAY
    leg = _cpi([0.0, 0.0, 0.01, 0.0]).with_caps([None, -0.03, None, -0.01]).with_floors([0.01, None, None, -0.02])
    assert _describe(leg.build()) == _CASES["CPI leg"]
    with pytest.raises(LibraryException) as refused:
        _cpi([0.0, 0.01, 0.0, 0.0]).with_caps([None, 0.03, None, None]).build()
    assert str(refused.value) == _CASES["CPI leg, a cap for a rate that is not zero"]
