"""Fixing days of floating-rate coupons that get none, zero or some.

Reference: ``migration-harness/cpp/probes/java/cashflows/fixing_days_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCmsCoupon, CappedFlooredIborCoupon
from pquantlib.cashflows.cms_coupon import CmsCoupon
from pquantlib.cashflows.cms_spread_coupon import CmsSpreadCoupon
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.multiple_resets_coupon import MultipleResetsCoupon
from pquantlib.cashflows.range_accrual import RangeAccrualFloatersCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.coupons.cms_spread_coupon import CappedFlooredCmsSpreadCoupon
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.ibor.gbp_libor import GBPLibor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_spread_index import SwapSpreadIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/cashflows/fixing/days")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_START, _END = Date.from_ymd(21, Month.September, 2015), Date.from_ymd(21, Month.March, 2016)
_SCHEDULE = Schedule([_START, Date.from_ymd(21, Month.December, 2015), _END])


def _makers() -> dict[str, Callable[[int | None], FloatingRateCoupon]]:
    curve = FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed())
    euribor, libor = Euribor6M(curve), GBPLibor(Period(6, TimeUnit.Months), curve)
    swap10, swap2 = (EuriborSwapIsdaFixA(Period(n, TimeUnit.Years), curve) for n in (10, 2))
    swap_spread = SwapSpreadIndex("CMS10Y-2Y", swap10, swap2)
    return {
        "Ibor coupon": lambda n: IborCoupon(_END, 100.0, _START, _END, n, euribor),
        "Ibor coupon on an index without fixing days": lambda n: IborCoupon(_END, 100.0, _START, _END, n, libor),
        "capped Ibor coupon": lambda n: CappedFlooredIborCoupon(
            _END, 100.0, _START, _END, n, euribor, 1.0, 0.0, 0.03
        ),
        "CMS coupon": lambda n: CmsCoupon(_END, 100.0, _START, _END, n, swap10),
        "capped CMS coupon": lambda n: CappedFlooredCmsCoupon(_END, 100.0, _START, _END, n, swap10, 1.0, 0.0, 0.03),
        "CMS spread coupon": lambda n: CmsSpreadCoupon(_END, 100.0, _START, _END, n, swap_spread),
        "capped CMS spread coupon": lambda n: CappedFlooredCmsSpreadCoupon(
            _END, 100.0, _START, _END, n, swap_spread, 1.0, 0.0, 0.03
        ),
        "multiple resets coupon": lambda n: MultipleResetsCoupon(_END, 100.0, _SCHEDULE, n, euribor),
        "range accrual coupon": lambda n: RangeAccrualFloatersCoupon(
            _END, 100.0, euribor, _START, _END, n, Actual365Fixed(), 1.0, 0.0, _START, _END, _SCHEDULE, 0.01, 0.05
        ),
    }


@pytest.mark.parametrize("name", _CASES)
def test_fixing_days(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    for given, days in (("none", None), ("zero", 0), ("three", 3)):
        coupon, expected = _makers()[name](days), _CASES[name][given]
        assert coupon.fixing_days() == expected["fixingDays"], given
        assert coupon.fixing_date().serial_number() == expected["fixingDate"], given
