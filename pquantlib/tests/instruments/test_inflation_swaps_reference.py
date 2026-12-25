"""CPISwap and ZeroCouponInflationSwap: legs, values and fair rates.

C++ probe: migration-harness/cpp/probes/v143_inst_inflationswaps/probe.cpp.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.cpi_swap import CPISwap
from pquantlib.instruments.swap import Swap, SwapType
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REFERENCE = load("v143/inst/inflationswaps")
_TODAY = Date.from_ymd(3, Month.March, 2025)
_MODIFIED = BusinessDayConvention.ModifiedFollowing


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual365Fixed())


def _index() -> UKRPI:
    index = UKRPI(
        InterpolatedZeroInflationCurve(
            _TODAY,
            [
                Date.from_ymd(1, Month.January, 2025),
                Date.from_ymd(3, Month.March, 2027),
                Date.from_ymd(3, Month.March, 2035),
            ],
            [0.02, 0.03, 0.025],
            Frequency.Monthly,
            Actual365Fixed(),
        )
    )
    for k in range(61):
        index.add_fixing(
            Date.from_ymd(1, Month.January, 2020) + Period(k, TimeUnit.Months), 290.0 + 1.5 * k + 0.25 * (k % 3)
        )
    return index


def _schedule(months: int) -> Schedule:
    return Schedule.from_rule(
        Date.from_ymd(17, Month.March, 2025),
        Date.from_ymd(17, Month.March, 2029),
        Period(months, TimeUnit.Months),
        TARGET(),
        _MODIFIED,
        _MODIFIED,
        DateGeneration.Backward,
        False,
    )


def _interpolation(case: dict[str, Any]) -> InterpolationType:
    return InterpolationType.Linear if case["linear"] else InterpolationType.Flat


def _swap_type(case: dict[str, Any]) -> SwapType:
    return SwapType.Payer if case["payer"] else SwapType.Receiver


def _check_leg(leg: Sequence[CashFlow], expected: list[list[float]]) -> None:
    assert [cf.date().serial_number() for cf in leg] == [d for d, _ in expected]
    for cf, (_, amount) in zip(leg, expected, strict=True):
        tolerance.tight(cf.amount(), amount)


def _check_swap(swap: Swap, case: dict[str, Any]) -> None:
    for i in (0, 1):
        _check_leg(swap.leg(i), case["legs"][i])
        tolerance.tight(swap.leg_npv(i), case["leg_npv"][i])
        tolerance.tight(swap.leg_bps(i), case["leg_bps"][i])
    tolerance.tight(swap.npv(), case["npv"])


@pytest.mark.parametrize("case", _REFERENCE["cpi"])
def test_cpi_swap(case: dict[str, Any]) -> None:
    floating = (
        _schedule(6)
        if case["coupons"]
        else Schedule([Date.from_ymd(17, Month.March, 2029)], calendar=UnitedKingdom(), convention=_MODIFIED)
    )
    swap = CPISwap(
        type_=_swap_type(case),
        nominal=100.0,
        subtract_inflation_nominal=case["subtract"],
        spread=0.001,
        float_day_count=Actual360(),
        float_schedule=floating,
        float_payment_roll=_MODIFIED,
        fixing_days=2,
        float_index=Euribor(Period(6, TimeUnit.Months), _flat(0.03)),
        fixed_rate=0.01,
        base_cpi=330.0,
        fixed_day_count=Actual365Fixed(),
        fixed_schedule=_schedule(12),
        fixed_payment_roll=_MODIFIED,
        observation_lag=Period(3, TimeUnit.Months),
        fixed_index=_index(),
        observation_interpolation=_interpolation(case),
        inflation_nominal=case["inflation_nominal"],
    )
    swap.set_pricing_engine(DiscountingSwapEngine(_flat(0.02)))
    _check_swap(swap, case)
    tolerance.tight(swap.fair_rate(), case["fair_rate"])
    if case["coupons"]:
        tolerance.tight(swap.fair_spread(), case["fair_spread"])


def _zero_coupon(
    swap_type: SwapType, start: Date, maturity: Date, lag: Period, interpolation: InterpolationType
) -> ZeroCouponInflationSwap:
    return ZeroCouponInflationSwap(
        type_=swap_type,
        nominal=100.0,
        start_date=start,
        maturity=maturity,
        fix_calendar=UnitedKingdom(),
        fix_convention=_MODIFIED,
        day_counter=Actual365Fixed(),
        fixed_rate=0.03,
        index=_index(),
        observation_lag=lag,
        observation_interpolation=interpolation,
    )


@pytest.mark.parametrize("case", _REFERENCE["zero_coupon"])
def test_zero_coupon_inflation_swap(case: dict[str, Any]) -> None:
    swap = _zero_coupon(
        _swap_type(case),
        Date.from_ymd(16, Month.June, 2020),
        Date(case["maturity"]),
        Period(3, TimeUnit.Months),
        _interpolation(case),
    )
    # needs no engine
    tolerance.tight(swap.fair_rate(), case["fair_rate"])
    swap.set_pricing_engine(DiscountingSwapEngine(_flat(0.02)))
    _check_swap(swap, case)
    tolerance.tight(swap.fixed_leg_bps(), case["fixed_leg_bps"])


@pytest.mark.parametrize("case", _REFERENCE["lags"])
def test_zero_coupon_inflation_swap_observation_lag(case: dict[str, Any]) -> None:
    lag = Period(case["length"], TimeUnit(case["units"]))
    try:
        _zero_coupon(
            SwapType.Payer,
            Date.from_ymd(16, Month.June, 2021),
            Date.from_ymd(16, Month.May, 2025),
            lag,
            _interpolation(case),
        )
        outcome = "built"
    except LibraryException as e:
        outcome = str(e)
    assert outcome == case["outcome"]
