"""OvernightIndexedCoupon and its default pricers under every fixing convention.

Probe source: migration-harness/cpp/probes/v143_cf_overnightcoupon/probe.cpp
Reference:    migration-harness/references/v143/cf/overnightcoupon.json

Lookback, lockout, observation shift, telescopic value dates, a spread that
compounds daily and a rounded rate each change different dates or numbers, so
the schedule is checked next to the rate. The coupons are built from the inputs
the probe printed with its results.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.overnight_indexed_coupon_pricer import (
    ArithmeticAveragedOvernightIndexedCouponPricer,
    CompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.currencies.america import USDCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_REF = reference_reader.load("v143/cf/overnightcoupon")
_FIXINGS = _REF["fixings"]
_CASES = [k for k, v in _REF.items() if k != "fixings" and "error" not in v]
_ERRORS = [k for k, v in _REF.items() if "error" in v]


def _date(serial: int | None) -> Date | None:
    return None if serial is None else Date(serial)


def _serials(dates: list[Date]) -> list[int]:
    return [d.serial_number() for d in dates]


def _index(name: str, curve: YieldTermStructure | None) -> OvernightIndex:
    if name == "sofr":
        return Sofr(curve)
    if name == "estr":
        return Estr(curve)
    calendar = UnitedStates(UnitedStates.Market.SOFR)
    return OvernightIndex(name, 1 if name == "delayed" else 0, USDCurrency(), calendar, Actual360(), curve)


def _check(actual: float, expected: float) -> None:
    if math.isnan(expected):
        assert math.isnan(actual)
    else:
        tolerance.tight(actual, expected)


def _normalized(message: str) -> str:
    """Error text with dates as serial numbers and without blanks, which C++ prints its own way."""

    def long_date(m: re.Match[str]) -> str:
        return str(Date.from_ymd(int(m[2]), Month[m[1]], int(m[3])).serial_number())

    def iso_date(m: re.Match[str]) -> str:
        return str(Date.from_ymd(int(m[3]), Month(int(m[2])), int(m[1])).serial_number())

    message = re.sub(r"([A-Z][a-z]+) (\d+)(?:st|nd|rd|th), (\d{4})", long_date, message)
    message = re.sub(r"(\d{4})-(\d\d)-(\d\d)", iso_date, message)
    return message.replace(" ", "")


def _coupon(inputs: dict[str, Any]) -> OvernightIndexedCoupon:
    today = Date(inputs["eval"])
    ObservableSettings().evaluation_date = today
    curve: YieldTermStructure | None = None
    if inputs["curve_end"] is not None:
        curve = InterpolatedDiscountCurve([today, Date(inputs["curve_end"])], [1.0, 0.99], Actual360())
    elif inputs["curve_rate"] is not None:
        curve = FlatForward.from_rate(today, inputs["curve_rate"], Actual360())
    coupon = OvernightIndexedCoupon(
        Date(inputs["payment"]),
        1_000_000.0,
        Date(inputs["start"]),
        Date(inputs["end"]),
        _index(inputs["index"], curve),
        inputs["gearing"],
        inputs["spread"],
        day_counter=Actual365Fixed() if inputs["act365"] else None,
        telescopic_value_dates=inputs["telescopic"],
        averaging_method=RateAveraging.Simple if inputs["simple"] else RateAveraging.Compound,
        lookback_days=inputs["lookback"],
        lockout_days=inputs["lockout"],
        apply_observation_shift=inputs["shift"],
        compound_spread_daily=inputs["compound_spread"],
        rate_computation_start_date=_date(inputs["rate_start"]),
        rate_computation_end_date=_date(inputs["rate_end"]),
        ex_coupon_date=_date(inputs["ex_coupon"]),
        rounding_precision=inputs["rounding"],
    )
    if inputs["pricer"] is not None:
        coupon.set_pricer(ArithmeticAveragedOvernightIndexedCouponPricer(*inputs["pricer"]))
    return coupon


@pytest.fixture(autouse=True)
def stored_fixings() -> Iterator[None]:
    indexes = {name: _index(name, None) for name in _FIXINGS}
    for name, index in indexes.items():
        index.clear_fixings()
        for serial, value in _FIXINGS[name]:
            index.add_fixing(Date(serial), value)
    yield
    for index in indexes.values():
        index.clear_fixings()
    ObservableSettings().evaluation_date = None


@pytest.mark.parametrize("key", _CASES)
def test_schedule(key: str) -> None:
    ref = _REF[key]
    coupon = _coupon(ref["inputs"])
    assert coupon.fixing_days() == ref["fixing_days"]
    assert coupon.lockout_days() == ref["lockout_days"]
    assert coupon.apply_observation_shift() is ref["apply_observation_shift"]
    assert coupon.can_apply_telescopic_formula() is ref["can_apply_telescopic_formula"]
    assert coupon.fixing_date().serial_number() == ref["fixing_date"]
    assert _serials(coupon.value_dates()) == ref["value_dates"]
    assert _serials(coupon.fixing_dates()) == ref["fixing_dates"]
    assert _serials(coupon.interest_dates()) == ref["interest_dates"]
    assert len(coupon.dt()) == len(ref["dt"])
    for actual, expected in zip(coupon.dt(), ref["dt"], strict=True):
        tolerance.tight(actual, expected)


@pytest.mark.parametrize("key", _CASES)
def test_rate_and_amount(key: str) -> None:
    ref = _REF[key]
    coupon = _coupon(ref["inputs"])
    _check(coupon.rate(), ref["rate"])
    _check(coupon.amount(), ref["amount"])
    _check(coupon.effective_spread(), ref["effective_spread"])
    if "effective_index_fixing" in ref:
        _check(coupon.effective_index_fixing(), ref["effective_index_fixing"])


@pytest.mark.parametrize("key", _CASES)
def test_accrued_amount(key: str) -> None:
    """The accrued amount averages the fixings up to the date, not over the whole coupon."""
    ref = _REF[key]
    coupon = _coupon(ref["inputs"])
    for serial, expected in ref["accrued"]:
        _check(coupon.accrued_amount(Date(serial)), expected)


@pytest.mark.parametrize("key", _ERRORS)
def test_rejected(key: str) -> None:
    ref = _REF[key]
    if ref["error_in"] == "rate":
        coupon = _coupon(ref["inputs"])
        with pytest.raises(LibraryException) as error:
            coupon.rate()
    else:
        with pytest.raises(LibraryException) as error:
            _coupon(ref["inputs"])
    assert _normalized(str(error.value)) == _normalized(ref["error"])


def test_default_pricer_follows_the_averaging_method() -> None:
    compounded = _coupon(_REF["current"]["inputs"]).pricer()
    assert type(compounded) is CompoundingOvernightIndexedCouponPricer
    averaged = _coupon(_REF["simple_current"]["inputs"]).pricer()
    assert type(averaged) is ArithmeticAveragedOvernightIndexedCouponPricer


def test_index_fixings() -> None:
    """One fixing per fixing date, repeated over the lockout period."""
    ref = _REF["past_lockout3"]
    fixings = _coupon(ref["inputs"]).index_fixings()
    stored = dict(_FIXINGS["sofr"])
    assert fixings == [stored[serial] for serial in ref["fixing_dates"]]
    assert fixings[-1] == fixings[-4]


def test_averaged_coupon_has_no_effective_index_fixing() -> None:
    coupon = _coupon(_REF["simple_past"]["inputs"])
    with pytest.raises(LibraryException, match="does not have an effectiveIndexFixing"):
        coupon.effective_index_fixing()
