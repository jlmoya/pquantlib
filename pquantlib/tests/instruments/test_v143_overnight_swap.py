"""Fixing conventions of OvernightIndexedSwap, built directly and through MakeOIS.

Probe source: migration-harness/cpp/probes/v143_inst_overnightswap/probe.cpp
Reference:    migration-harness/references/v143/inst/overnightswap.json
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.make_ois import MakeOIS, make_ois
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/inst/overnightswap")
_TODAY = Date.from_ymd(23, Month.November, 2021)
_START = Date.from_ymd(4, Month.November, 2021)
_END = Date.from_ymd(4, Month.November, 2023)
_CASES = [key for key in _REF if key != "fixings"]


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


def _curve() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.0200, Actual360())


def _schedule(tenor: Period) -> Schedule:
    return Schedule.from_rule(
        effective_date=_START,
        termination_date=_END,
        tenor=tenor,
        calendar=UnitedStates(UnitedStates.Market.SOFR),
        convention=BusinessDayConvention.ModifiedFollowing,
        termination_date_convention=BusinessDayConvention.ModifiedFollowing,
        rule=DateGeneration.Backward,
        end_of_month=False,
    )


def _averaging(inputs: dict[str, Any]) -> RateAveraging:
    return RateAveraging.Simple if inputs["simple"] else RateAveraging.Compound


def _made(inputs: dict[str, Any]) -> OvernightIndexedSwap:
    builder = (
        MakeOIS(Period(2, TimeUnit.Years), Sofr(_curve()), inputs["fixed_rate"])
        .with_nominal(inputs["fixed_nominals"][0])
        .with_effective_date(_START)
        .with_termination_date(_END)
        .with_overnight_leg_payment_frequency(Frequency.Semiannual)
        .with_overnight_leg_spread(inputs["spread"])
        .with_payment_lag(inputs["lag"])
        .with_payment_adjustment(BusinessDayConvention(inputs["adjustment"]))
        .with_telescopic_value_dates(inputs["telescopic"])
        .with_averaging_method(_averaging(inputs))
        .with_lookback_days(inputs["lookback"])
        .with_lockout_days(inputs["lockout"])
        .with_observation_shift(inputs["shift"])
    )
    if inputs["target"]:
        builder.with_payment_calendar(TARGET())
    return builder.build()


def _made_by_facade(inputs: dict[str, Any]) -> OvernightIndexedSwap:
    return make_ois(
        Period(2, TimeUnit.Years),
        Sofr(_curve()),
        inputs["fixed_rate"],
        nominal=inputs["fixed_nominals"][0],
        effective_date=_START,
        termination_date=_END,
        overnight_leg_payment_frequency=Frequency.Semiannual,
        overnight_leg_spread=inputs["spread"],
        payment_lag=inputs["lag"],
        payment_adjustment=BusinessDayConvention(inputs["adjustment"]),
        payment_calendar=TARGET() if inputs["target"] else None,
        telescopic_value_dates=inputs["telescopic"],
        averaging_method=_averaging(inputs),
        lookback_days=inputs["lookback"],
        lockout_days=inputs["lockout"],
        apply_observation_shift=inputs["shift"],
    )


def _constructed(inputs: dict[str, Any]) -> OvernightIndexedSwap:
    swap = OvernightIndexedSwap(
        SwapType.Payer,
        inputs["fixed_nominals"],
        _schedule(Period(1, TimeUnit.Years)),
        inputs["fixed_rate"],
        Actual360(),
        Sofr(_curve()),
        inputs["spread"],
        inputs["lag"],
        BusinessDayConvention(inputs["adjustment"]),
        TARGET() if inputs["target"] else None,
        inputs["telescopic"],
        _averaging(inputs),
        inputs["lookback"],
        inputs["lockout"],
        inputs["shift"],
        overnight_nominals=inputs["overnight_nominals"],
        overnight_schedule=_schedule(Period(6, TimeUnit.Months)),
    )
    swap.set_pricing_engine(DiscountingSwapEngine(_curve(), include_settlement_date_flows=False))
    return swap


def _check(swap: OvernightIndexedSwap, ref: dict[str, Any]) -> None:
    assert int(swap.payment_frequency()) == ref["payment_frequency"]
    assert swap.payment_lag() == ref["payment_lag"]
    calendar = swap.payment_calendar()
    assert (None if calendar is None else calendar.name()) == ref["payment_calendar"]
    assert swap.telescopic_value_dates() is ref["telescopic"]
    assert (swap.averaging_method() == RateAveraging.Simple) is ref["simple"]
    assert swap.lookback_days() == ref["lookback"]
    assert swap.lockout_days() == ref["lockout"]
    assert swap.apply_observation_shift() is ref["shift"]
    assert swap.overnight_nominals() == ref["inputs"]["overnight_nominals"]

    leg = swap.overnight_leg()
    assert len(leg) == len(ref["overnight_leg"])
    for coupon, (payment, n_fixings, rate, amount) in zip(leg, ref["overnight_leg"], strict=True):
        assert isinstance(coupon, OvernightIndexedCoupon)
        assert coupon.date().serial_number() == payment
        assert len(coupon.fixing_dates()) == n_fixings
        tight(coupon.rate(), rate)
        tight(coupon.amount(), amount)
    assert len(swap.fixed_leg()) == len(ref["fixed_leg"])
    for coupon, (payment, amount) in zip(swap.fixed_leg(), ref["fixed_leg"], strict=True):
        assert coupon.date().serial_number() == payment
        tight(coupon.amount(), amount)

    tight(swap.fixed_rate(), ref["fixed_rate"])
    tight(swap.npv(), ref["npv"])
    tight(swap.fair_rate(), ref["fair_rate"])
    tight(swap.fair_spread(), ref["fair_spread"])
    tight(swap.fixed_leg_bps(), ref["fixed_leg_bps"])
    tight(swap.fixed_leg_npv(), ref["fixed_leg_npv"])
    tight(swap.overnight_leg_bps(), ref["overnight_leg_bps"])
    tight(swap.overnight_leg_npv(), ref["overnight_leg_npv"])


@pytest.mark.parametrize("key", [k for k in _CASES if not k.startswith("make_")])
def test_constructor(key: str) -> None:
    _check(_constructed(_REF[key]["inputs"]), _REF[key])


@pytest.mark.parametrize("key", [k for k in _CASES if k.startswith("make_")])
def test_make_ois(key: str) -> None:
    _check(_made(_REF[key]["inputs"]), _REF[key])


@pytest.mark.parametrize("key", [k for k in _CASES if k.startswith("make_")])
def test_make_ois_facade(key: str) -> None:
    _check(_made_by_facade(_REF[key]["inputs"]), _REF[key])
