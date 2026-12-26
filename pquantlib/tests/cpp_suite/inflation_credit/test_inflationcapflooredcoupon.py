"""Capped, floored and collared coupons on year-on-year inflation.

# C++ parity: test-suite/inflationcapflooredcoupon.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.inflation_coupon_pricer import set_coupon_pricer
from pquantlib.cashflows.yoy_inflation_coupon_pricer import (
    BachelierYoYInflationCouponPricer,
    BlackYoYInflationCouponPricer,
    UnitDisplacedBlackYoYInflationCouponPricer,
)
from pquantlib.instruments.swap import Swap
from pquantlib.instruments.yoy_inflation_capfloor import (
    YoYInflationCap,
    YoYInflationCapFloor,
    YoYInflationCollar,
    YoYInflationFloor,
)
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks
from tests.cpp_suite.inflation_credit._yoy_market import LENGTHS, VOLATILITIES, YoYMarket

_PRICERS = (
    BlackYoYInflationCouponPricer,
    UnitDisplacedBlackYoYInflationCouponPricer,
    BachelierYoYInflationCouponPricer,
)


def _cap_floored_leg(
    market: YoYMarket,
    which: int,
    start: Date,
    length: int,
    caps: Sequence[float],
    floors: Sequence[float],
    volatility: float,
    gearing: float = 1.0,
    spread: float = 0.0,
) -> list[CashFlow]:
    leg = (
        market.leg_builder(start, length)
        .with_gearings([gearing] * length)
        .with_spreads([spread] * length)
        .with_caps(caps)
        .with_floors(floors)
        .build()
    )
    set_coupon_pricer(leg, _PRICERS[which](market.nominal_curve, market.volatility(volatility)))
    return leg


def _zero_rate_leg(market: YoYMarket, start: Date, length: int) -> list[CashFlow]:
    schedule = Schedule.from_rule(
        start,
        market.calendar.advance(start, length, TimeUnit.Years, market.convention),
        Period.from_frequency(market.frequency),
        market.calendar,
        market.convention,
        market.convention,
        DateGeneration.Forward,
        False,
    )
    return (
        FixedRateLeg(schedule)
        .with_notionals(market.nominal)
        .with_coupon_rates([0.0] * length, market.day_counter)
        .build()
    )


def test_decomposition() -> None:
    """A capped, floored or collared leg is a plain one and an option.

    With a rate ``a * r + b`` and ``a > 0`` the option is on the leg that pays that rate. With ``a < 0`` it is ``|a|``
    options of the other kind on ``r``, whose strikes are ``(strike - b) / a``::

        min(a r + b, K) = (a r + b) - max(a r + b - K, 0)     a > 0: less a cap,    a < 0: less |a| floors
        max(a r + b, K) = (a r + b) + max(K - a r - b, 0)     a > 0: plus a floor,  a < 0: plus |a| caps
    """
    market = YoYMarket()
    start, length, volatility, which = market.settlement, 7, 0.01, 0
    floor_strike, cap_strike = 0.05, 0.10
    caps, floors = [cap_strike] * length, [floor_strike] * length
    zero_leg = _zero_rate_leg(market, start, length)
    engine = DiscountingSwapEngine(market.nominal_curve)

    def yoy_leg(gearing: float, spread: float) -> list[CashFlow]:
        return (
            market.leg_builder(start, length)
            .with_gearings([gearing] * length)
            .with_spreads([spread] * length)
            .build()
        )

    def swap_npv(leg: list[CashFlow]) -> float:
        swap = Swap.from_legs(zero_leg, leg)
        swap.set_pricing_engine(engine)
        return swap.npv()

    def option_npv(option: YoYInflationCapFloor) -> float:
        option.set_pricing_engine(market.engine(volatility, which))
        return option.npv()

    plain_leg = yoy_leg(1.0, 0.0)
    with Checks() as check:
        for gearing, spread in ((1.0, 0.0), (0.5, 0.002), (-1.5, 0.12)):
            floating = yoy_leg(gearing, spread)
            vanilla = swap_npv(floating)
            cap: YoYInflationCapFloor
            floor: YoYInflationCapFloor
            if gearing > 0:
                cap = YoYInflationCap(floating, [cap_strike])
                floor = YoYInflationFloor(floating, [floor_strike])
                collar = YoYInflationCollar(floating, [cap_strike], [floor_strike])
                expected = {
                    "capped": vanilla - option_npv(cap),
                    "floored": vanilla + option_npv(floor),
                    "collared": vanilla - option_npv(collar),
                }
            else:
                effective_cap = (cap_strike - spread) / gearing
                effective_floor = (floor_strike - spread) / gearing
                floor = YoYInflationFloor(plain_leg, [effective_cap])
                cap = YoYInflationCap(plain_leg, [effective_floor])
                collar = YoYInflationCollar(plain_leg, [effective_floor], [effective_cap])
                expected = {
                    "capped": vanilla + gearing * option_npv(floor),
                    "floored": vanilla - gearing * option_npv(cap),
                    "collared": vanilla - gearing * option_npv(collar),
                }
            for name, leg_caps, leg_floors in (
                ("capped", caps, []),
                ("floored", [], floors),
                ("collared", caps, floors),
            ):
                leg = _cap_floored_leg(
                    market, which, start, length, leg_caps, leg_floors, volatility, gearing, spread
                )
                check.close(swap_npv(leg), expected[name], 1e-10, name, "gearing", gearing)


@pytest.mark.parametrize("which", range(len(_PRICERS)))
def test_instrument_equality(which: int) -> None:
    """A capped leg is a swap against zero less a cap, a floored one is it plus a floor, whatever the model."""
    market = YoYMarket()
    start = market.nominal_curve.reference_date()
    with Checks() as check:
        for length in LENGTHS:
            leg = market.leg_builder(market.evaluation_date, length).build()
            swap = market.swap(length, 0.0)
            for strike in (0.01, 0.025, 0.029, 0.03, 0.031, 0.035, 0.07):
                strikes = [strike] * length
                for volatility in VOLATILITIES:
                    context = f"{length} years, strike {strike}, volatility {volatility}"
                    cap = market.cap(leg, strike, volatility, which)
                    capped_leg = _cap_floored_leg(market, which, start, length, strikes, [], volatility)
                    capped = CashFlows.npv_curve(capped_leg, market.nominal_curve, False)
                    check.close(capped, swap.npv() - cap.npv(), 1.0e-6, "capped", context)

                    floor = market.floor(leg, strike, volatility, which)
                    floored_leg = _cap_floored_leg(market, which, start, length, [], strikes, volatility)
                    floored = CashFlows.npv_curve(floored_leg, market.nominal_curve, False)
                    check.close(floored, swap.npv() + floor.npv(), 1.0e-6, "floored", context)
