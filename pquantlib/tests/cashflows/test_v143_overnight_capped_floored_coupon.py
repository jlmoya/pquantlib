"""CappedFlooredOvernightIndexedCoupon on every fixing convention of its underlying.

Probe source: migration-harness/cpp/probes/v143_cf_overnightcapfloor/probe.cpp
Reference:    migration-harness/references/v143/cf/overnightcapfloor.json
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.capped_floored_coupon import (
    CappedFlooredCoupon,
    CappedFlooredOvernightIndexedCoupon,
)
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.overnight_indexed_coupon_pricer import (
    ArithmeticAveragedOvernightIndexedCouponPricer,
    CompoundingOvernightIndexedCouponPricer,
    OvernightIndexedCouponPricer,
)
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import (
    ConstantOptionletVolatility,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_REF = reference_reader.load("v143/cf/overnightcapfloor")
_CASES = [k for k, v in _REF.items() if k != "fixings" and "error" not in v]
_TODAY = Date.from_ymd(23, Month.November, 2021)


@pytest.fixture(autouse=True)
def stored_fixings() -> Iterator[None]:
    ObservableSettings().evaluation_date = _TODAY
    index = Sofr()
    index.clear_fixings()
    for serial, value in _REF["fixings"]:
        index.add_fixing(Date(serial), value)
    yield
    index.clear_fixings()
    ObservableSettings().evaluation_date = None


def _underlying(inputs: dict[str, Any]) -> OvernightIndexedCoupon:
    curve = FlatForward.from_rate(_TODAY, inputs["curve_rate"], Actual360())
    return OvernightIndexedCoupon(
        Date(inputs["end"]),
        1_000_000.0,
        Date(inputs["start"]),
        Date(inputs["end"]),
        Sofr(curve),
        inputs["gearing"],
        inputs["spread"],
        averaging_method=RateAveraging.Simple if inputs["simple"] else RateAveraging.Compound,
        lookback_days=inputs["lookback"],
        lockout_days=inputs["lockout"],
        apply_observation_shift=inputs["shift"],
        compound_spread_daily=inputs["compound_spread"],
    )


def _coupon(inputs: dict[str, Any]) -> CappedFlooredOvernightIndexedCoupon:
    return CappedFlooredOvernightIndexedCoupon(
        _underlying(inputs), inputs["cap"], inputs["floor"], inputs["naked"], inputs["daily"]
    )


def _pricer(inputs: dict[str, Any]) -> OvernightIndexedCouponPricer:
    normal = inputs["normal_vol"]
    vol = ConstantOptionletVolatility(
        business_day_convention=BusinessDayConvention.Following,
        volatility=0.0020 if normal else 0.30,
        calendar=NullCalendar(),
        day_counter=Actual365Fixed(),
        reference_date=_TODAY,
        volatility_type=VolatilityType.Normal if normal else VolatilityType.ShiftedLognormal,
        displacement=0.0 if normal else 0.01,
    )
    if inputs["simple"]:
        return BlackAveragingOvernightIndexedCouponPricer(vol)
    return BlackCompoundingOvernightIndexedCouponPricer(vol)


def _check(actual: float | None, expected: float | None) -> None:
    if expected is None:
        assert actual is None
    else:
        assert actual is not None
        tolerance.tight(actual, expected)


@pytest.mark.parametrize("key", _CASES)
def test_strikes(key: str) -> None:
    ref = _REF[key]
    coupon = _coupon(ref["inputs"])
    assert coupon.is_capped() is ref["is_capped"]
    assert coupon.is_floored() is ref["is_floored"]
    _check(coupon.cap(), ref["cap"])
    _check(coupon.floor(), ref["floor"])
    _check(coupon.effective_cap(), ref["effective_cap"])
    _check(coupon.effective_floor(), ref["effective_floor"])


@pytest.mark.parametrize("key", _CASES)
def test_rate(key: str) -> None:
    ref = _REF[key]
    coupon = _coupon(ref["inputs"])
    if ref["inputs"]["leg_pricer"]:
        set_coupon_pricer([coupon], _pricer(ref["inputs"]))
    else:
        coupon.set_pricer(_pricer(ref["inputs"]))
    _check(coupon.underlying().rate(), ref["underlying_rate"])
    _check(coupon.rate(), ref["rate"])
    _check(coupon.amount(), ref["amount"])
    _check(coupon.accrued_amount(Date(ref["accrual_date"])), ref["accrued"])
    _check(coupon.effective_caplet_volatility(), ref["effective_caplet_volatility"])
    _check(coupon.effective_floorlet_volatility(), ref["effective_floorlet_volatility"])


def test_inspectors() -> None:
    inputs = _REF["current_spread_compounded_daily_cap"]["inputs"]
    coupon = _coupon(inputs)
    assert coupon.daily_cap_floor()
    assert coupon.compound_spread_daily()
    assert not coupon.naked_option()
    assert coupon.averaging_method() == RateAveraging.Compound
    # As in C++, this is not a kind of CappedFlooredCoupon: the helpers that
    # strip the cap or floor off those leave it alone.
    assert not isinstance(coupon, CappedFlooredCoupon)


def test_set_pricer_leaves_the_underlying_alone() -> None:
    inputs = _REF["current_period_cap"]["inputs"]
    coupon = _coupon(inputs)
    own_default = coupon.underlying().pricer()
    pricer = _pricer(inputs)
    coupon.set_pricer(pricer)
    assert coupon.pricer() is pricer
    assert coupon.underlying().pricer() is own_default


def test_set_coupon_pricer_reaches_the_underlying() -> None:
    inputs = _REF["current_period_cap"]["inputs"]
    coupon = _coupon(inputs)
    pricer = _pricer(inputs)
    set_coupon_pricer([coupon], pricer)
    assert coupon.pricer() is pricer
    assert coupon.underlying().pricer() is pricer
    tolerance.tight(coupon.rate(), _REF["current_period_cap"]["rate"])


def _error_inputs(**changes: Any) -> dict[str, Any]:
    return {**_REF["current_period_cap"]["inputs"], **changes}


_ERRORS: dict[str, Callable[[], object]] = {
    "error_cap_below_floor": lambda: _coupon(_error_inputs(cap=0.0125, floor=0.0135)),
    "error_geared_daily_cap_below_floor": lambda: _coupon(
        _error_inputs(cap=0.0125, floor=0.0135, gearing=-1.0, daily=True)
    ),
    "error_geared_compounded_spread": lambda: _coupon(_error_inputs(compound_spread=True, gearing=1.5)),
    "error_no_pricer": lambda: _coupon(_error_inputs()).rate(),
    "error_ibor_pricer": lambda: _coupon(_error_inputs()).set_pricer(BlackIborCouponPricer()),
    "error_leg_ibor_pricer_capped": lambda: set_coupon_pricer(
        [_coupon(_error_inputs())], BlackIborCouponPricer()
    ),
    "error_leg_averaging_pricer_capped": lambda: set_coupon_pricer(
        [_coupon(_error_inputs())], ArithmeticAveragedOvernightIndexedCouponPricer()
    ),
    "error_leg_averaging_pricer": lambda: set_coupon_pricer(
        [_underlying(_error_inputs())], ArithmeticAveragedOvernightIndexedCouponPricer()
    ),
    "error_leg_ibor_pricer": lambda: set_coupon_pricer(
        [_underlying(_error_inputs())], BlackIborCouponPricer()
    ),
    "error_leg_compounding_pricer_capped": lambda: set_coupon_pricer(
        [_coupon(_error_inputs(simple=True))], CompoundingOvernightIndexedCouponPricer()
    ),
    "error_leg_compounding_pricer": lambda: set_coupon_pricer(
        [_underlying(_error_inputs(simple=True))], CompoundingOvernightIndexedCouponPricer()
    ),
}


def test_every_error_is_covered() -> None:
    assert set(_ERRORS) == {k for k, v in _REF.items() if k != "fixings" and "error" in v}


@pytest.mark.parametrize("key", sorted(_ERRORS))
def test_rejected(key: str) -> None:
    with pytest.raises(LibraryException) as error:
        _ERRORS[key]()
    assert str(error.value) == _REF[key]["error"]
