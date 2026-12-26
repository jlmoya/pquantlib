"""RiskyAssetSwap at the end of its life against C++."""

from __future__ import annotations

from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.experimental.credit.risky_asset_swap import RiskyAssetSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check

_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_LIVES: Final[list[dict[str, Any]]] = load("java/experimental/credit/risky/asset/swap")["cases"]
_EXPIRIES: Final[list[dict[str, Any]]] = load("java/experimental/credit/risky/asset/swap/expiry")["cases"]


def _swap(reference: Date, fixed_leg: Schedule, float_leg: Schedule) -> RiskyAssetSwap:
    return RiskyAssetSwap(
        fixed_payer=True,
        nominal=100.0,
        fixed_schedule=fixed_leg,
        float_schedule=float_leg,
        fixed_day_counter=Thirty360(Convention.BondBasis),
        float_day_counter=Actual360(),
        spread=0.01,
        recovery_rate=0.4,
        yield_ts=FlatForward.from_rate(reference, 0.03, Actual365Fixed()),
        default_ts=FlatHazardRate.from_rate(reference, 0.02, Actual360()),
        coupon=0.05,
    )


@pytest.mark.parametrize("case", _LIVES, ids=lambda c: c["name"])
def test_value(case: dict[str, Any]) -> None:
    end = Date.from_ymd(18, Month.September, 2017)

    def leg(months: int) -> Schedule:
        following = BusinessDayConvention.Following
        tenor = Period(months, TimeUnit.Months)
        return Schedule.from_rule(_TODAY, end, tenor, TARGET(), following, following, DateGeneration.Forward, False)

    fixed_leg = leg(12) if case["inputs"]["end"] == end.serial_number() else Schedule([_TODAY, _TODAY])
    ObservableSettings().include_reference_date_events = case["inputs"]["include"]
    swap = _swap(_TODAY, fixed_leg, leg(6))
    actual: dict[str, Any] = {"expired": swap.is_expired(), "npv": swap.npv()}
    if not swap.is_expired():
        actual["fairSpread"] = swap.fair_spread()
    swap.set_pricing_engine(DiscountingSwapEngine(FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())))
    actual["withEngine"] = swap.npv()
    check(actual, case["expected"])


@pytest.mark.parametrize("case", _EXPIRIES, ids=lambda c: c["name"])
def test_life_ends_on_the_reference_date_of_the_curve(case: dict[str, Any]) -> None:
    end = Date.from_ymd(16, Month.September, 2016)
    ObservableSettings().evaluation_date = end + 1 if case["inputs"]["late"] else _TODAY
    leg = Schedule([_TODAY, end])
    assert _swap(_TODAY + case["inputs"]["days"], leg, leg).is_expired() is case["expected"]
