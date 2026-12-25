"""What OvernightLeg and overnight_leg hand on to their coupons.

Probe source: migration-harness/cpp/probes/v143_cf_overnightleg/probe.cpp
Reference:    migration-harness/references/v143/cf/overnightleg.json
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.cashflows.black_overnight_indexed_coupon_pricer import (
    BlackCompoundingOvernightIndexedCouponPricer,
)
from pquantlib.cashflows.capped_floored_coupon import CappedFlooredOvernightIndexedCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.fixed_rate_coupon import FixedRateCoupon
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon, OvernightLeg
from pquantlib.cashflows.overnight_leg import overnight_leg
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
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/cf/overnightleg")
_TODAY = Date.from_ymd(23, Month.November, 2021)
_NOMINAL = 1_000_000.0
_SPREAD = 0.0015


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


def _index() -> Sofr:
    return Sofr(FlatForward.from_rate(_TODAY, 0.0200, Actual360()))


def _schedule() -> Schedule:
    """Quarterly, with a short first period."""
    return Schedule.from_rule(
        effective_date=Date.from_ymd(4, Month.November, 2021),
        termination_date=Date.from_ymd(14, Month.October, 2022),
        tenor=Period(3, TimeUnit.Months),
        calendar=UnitedStates(UnitedStates.Market.SOFR),
        convention=BusinessDayConvention.ModifiedFollowing,
        termination_date_convention=BusinessDayConvention.ModifiedFollowing,
        rule=DateGeneration.Backward,
        end_of_month=False,
    )


def _black_pricer() -> BlackCompoundingOvernightIndexedCouponPricer:
    return BlackCompoundingOvernightIndexedCouponPricer(
        ConstantOptionletVolatility(
            business_day_convention=BusinessDayConvention.Following,
            volatility=0.30,
            calendar=NullCalendar(),
            day_counter=Actual365Fixed(),
            reference_date=_TODAY,
            volatility_type=VolatilityType.ShiftedLognormal,
            displacement=0.01,
        )
    )


_SETTERS: dict[str, Callable[[OvernightLeg], OvernightLeg]] = {
    "default": lambda leg: leg,
    "telescopic": lambda leg: leg.with_telescopic_value_dates(True),
    "averaged": lambda leg: leg.with_averaging_method(RateAveraging.Simple),
    "averaged_telescopic": lambda leg: leg.with_averaging_method(
        RateAveraging.Simple
    ).with_telescopic_value_dates(True),
    "lookback": lambda leg: leg.with_lookback_days(3),
    "lockout": lambda leg: leg.with_lockout_days(4),
    "lookback_shift": lambda leg: leg.with_lookback_days(3).with_observation_shift(),
    "compounded_spread": lambda leg: leg.compounding_spread_daily(),
    "rounding": lambda leg: leg.with_rounding_precision(4),
    "daily_caps": lambda leg: leg.with_caps(0.0210)
    .with_daily_cap_floor()
    .with_coupon_pricer(_black_pricer()),
    "period_caps": lambda leg: leg.with_caps(0.0210).with_coupon_pricer(_black_pricer()),
    "last_days": lambda leg: leg.with_lookback_days(2).with_last_recent_period(Period(1, TimeUnit.Weeks)),
    "everything": lambda leg: (
        leg.with_payment_lag(2)
        .with_telescopic_value_dates(True)
        .with_lookback_days(3)
        .with_lockout_days(2)
        .with_observation_shift()
        .compounding_spread_daily()
        .with_rounding_precision(5)
    ),
    "tiny_gearing": lambda leg: leg.with_gearings(1.0e-30).with_payment_day_counter(Actual360()),
}

# The same setters as keyword arguments, as far as the facade has them.
_KEYWORDS: dict[str, dict[str, Any]] = {
    "default": {},
    "telescopic": {"telescopic_value_dates": True},
    "averaged": {"averaging_method": RateAveraging.Simple},
    "averaged_telescopic": {"averaging_method": RateAveraging.Simple, "telescopic_value_dates": True},
    "lookback": {"lookback_days": 3},
    "lockout": {"lockout_days": 4},
    "lookback_shift": {"lookback_days": 3, "apply_observation_shift": True},
    "compounded_spread": {"compound_spread_daily": True},
    "rounding": {"rounding_precision": 4},
    "everything": {
        "payment_lag": 2,
        "telescopic_value_dates": True,
        "lookback_days": 3,
        "lockout_days": 2,
        "apply_observation_shift": True,
        "compound_spread_daily": True,
        "rounding_precision": 5,
    },
}


def _check(leg: list[CashFlow], ref: list[dict[str, Any]]) -> None:
    assert len(leg) == len(ref)
    for cf, expected in zip(leg, ref, strict=True):
        assert isinstance(cf, Coupon)
        assert cf.date().serial_number() == expected["payment"]
        assert cf.reference_period_start().serial_number() == expected["ref_start"]
        assert cf.reference_period_end().serial_number() == expected["ref_end"]
        coupon: Coupon = cf
        if expected["daily_cap_floor"] is not None:
            assert isinstance(cf, CappedFlooredOvernightIndexedCoupon)
            assert cf.daily_cap_floor() is expected["daily_cap_floor"]
            coupon = cf.underlying()
        if "rate_start" in expected:
            assert isinstance(coupon, OvernightIndexedCoupon)
            assert coupon.rate_computation_start_date().serial_number() == expected["rate_start"]
            assert coupon.rate_computation_end_date().serial_number() == expected["rate_end"]
            assert coupon.fixing_days() == expected["fixing_days"]
            assert coupon.lockout_days() == expected["lockout"]
            assert coupon.apply_observation_shift() is expected["shift"]
            assert coupon.compound_spread_daily() is expected["compound_spread"]
            assert (coupon.averaging_method() == RateAveraging.Simple) is expected["simple"]
            assert len(coupon.fixing_dates()) == expected["n_fixings"]
        else:
            assert isinstance(cf, FixedRateCoupon)
        tolerance.tight(cf.rate(), expected["rate"])
        tolerance.tight(cf.amount(), expected["amount"])


@pytest.mark.parametrize("key", [k for k, v in _REF.items() if isinstance(v, list) and k != "fixings"])
def test_builder(key: str) -> None:
    builder = OvernightLeg(_schedule(), _index()).with_notionals(_NOMINAL).with_spreads(_SPREAD)
    _check(_SETTERS[key](builder).build(), _REF[key])


@pytest.mark.parametrize("key", sorted(_KEYWORDS))
def test_facade(key: str) -> None:
    _check(overnight_leg(_schedule(), _index(), [_NOMINAL], spreads=_SPREAD, **_KEYWORDS[key]), _REF[key])


def test_averaging_excludes_lookback() -> None:
    builder = (
        OvernightLeg(_schedule(), _index())
        .with_notionals(1.0)
        .with_averaging_method(RateAveraging.Simple)
        .with_lookback_days(2)
    )
    with pytest.raises(LibraryException) as error:
        builder.build()
    assert str(error.value) == _REF["error_averaged_lookback"]


def test_irregular_period_needs_a_tenor() -> None:
    dates = Schedule(
        [
            Date.from_ymd(4, Month.November, 2021),
            Date.from_ymd(14, Month.January, 2022),
            Date.from_ymd(14, Month.April, 2022),
        ],
        is_regular=[False, True],
    )
    with pytest.raises(LibraryException) as error:
        OvernightLeg(dates, _index()).with_notionals(1.0).build()
    assert str(error.value) == _REF["error_irregular_without_tenor"]
