"""The dates and times behind the fixing of an IborCoupon, and the forecast fixing, compared with C++.

Par and indexed coupons, in advance and in arrears; one coupon starts every nine days over two years.

Reference: migration-harness/references/java/cashflows/ibor/coupon/dates.json
Probe:     migration-harness/cpp/probes/java/cashflows/ibor_coupon_dates_probe.cpp
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.gbp_libor import GBPLibor
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/cashflows/ibor/coupon/dates")["cases"]
_TODAY = Date.from_ymd(15, Month.January, 2026)


def _index(name: str) -> IborIndex:
    curve = FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())
    return {
        "Euribor6M": Euribor(Period(6, TimeUnit.Months), curve),
        "Euribor1W": Euribor(Period(1, TimeUnit.Weeks), curve),
        "USDLibor3M": USDLibor(Period(3, TimeUnit.Months), curve),
        "GBPLibor6M": GBPLibor(Period(6, TimeUnit.Months), curve),
    }[name]


@pytest.fixture(autouse=True)
def _at_par_coupons() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    yield
    IborCoupon.Settings().create_at_par_coupons()


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_matches_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    inputs, expected = case["inputs"], case["expected"]
    if inputs["par"]:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    index = _index(inputs["index"])
    for i, row in enumerate(expected["dates"]):
        start, end = (Date(int(serial)) for serial in row.split()[:2])
        coupon = IborCoupon(
            end, 100.0, start, end, inputs["fixing_days"], index, 1.0, 0.0, None, None,
            index.day_counter(), inputs["arrears"],
        )
        coupon.set_pricer(BlackIborCouponPricer())
        dates = [
            start, end, coupon.fixing_date(), coupon.fixing_value_date(), coupon.fixing_maturity_date(),
            coupon.fixing_end_date(),
        ]
        assert " ".join(str(d.serial) for d in dates) == row, inputs["columns"]
        for name, actual in (
            ("spanningTime", coupon.spanning_time()),
            ("spanningTimeIndexMaturity", coupon.spanning_time_index_maturity()),
            ("indexFixing", coupon.index_fixing()),
        ):
            tolerance.tight(actual, expected[name][i], reason=f"{name} of coupon {i}")
