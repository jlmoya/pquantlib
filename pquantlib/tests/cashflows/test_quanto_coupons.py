"""Coupons, caplets and floorlets of ``BlackIborQuantoCouponPricer``, against C++.

Reference: ``migration-harness/cpp/probes/java/cashflows/quanto_coupon_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.quanto_coupon_pricer import BlackIborQuantoCouponPricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check, outcome

_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in load("java/cashflows/quanto/coupon")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.mark.parametrize("name", _CASES)
def test_against_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    index = Euribor.six_months(FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed()))
    index.add_fixing(Date.from_ymd(10, Month.September, 2015), 0.031, force_overwrite=True)
    caplets = ConstantOptionletVolatility(
        volatility=inputs["volatility"],
        business_day_convention=BusinessDayConvention.Following,
        day_counter=Actual365Fixed(),
        reference_date=_TODAY,
        calendar=TARGET(),
        volatility_type=VolatilityType.Normal if inputs["normal"] else VolatilityType.ShiftedLognormal,
        displacement=inputs["shift"],
    )
    fx = BlackConstantVol(reference_date=_TODAY, calendar=TARGET(), day_counter=Actual365Fixed(), volatility=0.15)
    coupon = IborCoupon(
        Date(inputs["payment"]),
        1000.0,
        Date(inputs["start"]),
        Date(inputs["end"]),
        2,
        index,
        1.5,
        0.002,
        day_counter=Actual360(),
        is_in_arrears=inputs["inArrears"],
    )
    pricer = BlackIborQuantoCouponPricer(fx, SimpleQuote(inputs["rho"]), caplets)
    both = CappedFlooredCoupon(coupon, 0.05, 0.04)
    both.set_pricer(pricer)
    found: dict[str, Any] = {"both": both.rate()}
    pricer.initialize(coupon)
    found |= {
        "rate": outcome(coupon.rate),
        "adjusted": outcome(coupon.adjusted_fixing),
        "swapletRate": outcome(pricer.swaplet_rate),
        "swapletPrice": outcome(pricer.swaplet_price),
        "capletRate": outcome(lambda: pricer.caplet_rate(0.035)),
        "capletPrice": outcome(lambda: pricer.caplet_price(0.035)),
        "floorletRate": outcome(lambda: pricer.floorlet_rate(0.028)),
        "floorletPrice": outcome(lambda: pricer.floorlet_price(0.028)),
    }
    check(found, expected)
