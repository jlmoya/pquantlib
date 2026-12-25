"""Caps and floors on overnight coupons with a volatility surface that starts within or after the fixings, against C++."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/cashflows/overnight/optionlet/corners")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


def _check(actual: float | None, expected: float | str | None) -> None:
    if expected == "absent":
        assert actual is None
        return
    assert actual is not None
    if expected is None:
        assert not math.isfinite(actual)
    else:
        assert isinstance(expected, float)
        tolerance.tight(actual, expected)


@pytest.mark.parametrize("name", _CASES)
def test_caplets_and_floorlets(name: str) -> None:
    given, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    end = Date(given["end"])
    coupon = OvernightIndexedCoupon(
        end + 2,
        100.0,
        Date(given["start"]),
        end,
        Eonia(FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())),
        averaging_method=RateAveraging.Simple if given["averaged"] else RateAveraging.Compound,
    )
    vol = ConstantOptionletVolatility(
        volatility=0.006 if given["normal"] else 0.2,
        reference_date=Date(given["reference"]),
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        day_counter=Actual365Fixed(),
        volatility_type=VolatilityType.Normal if given["normal"] else VolatilityType.ShiftedLognormal,
    )
    kind = (
        BlackAveragingOvernightIndexedCouponPricer
        if given["averaged"]
        else BlackCompoundingOvernightIndexedCouponPricer
    )
    for option in ("cap", "floor"):
        pricer = kind(vol, given["effective"])
        pricer.initialize(coupon)
        optionlet = pricer.caplet_rate if option == "cap" else pricer.floorlet_rate
        wanted = expected[option]
        if "message" in wanted:
            with pytest.raises(LibraryException, match=f"^{re.escape(wanted['message'])}"):
                optionlet(0.02, given["daily"])
            continue
        _check(optionlet(0.02, given["daily"]), wanted["rate"])
        _check(
            pricer.effective_caplet_volatility()
            if option == "cap"
            else pricer.effective_floorlet_volatility(),
            wanted["volatility"],
        )
