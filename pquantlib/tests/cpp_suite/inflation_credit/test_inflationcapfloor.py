"""Caps, floors and collars on year-on-year inflation.

# C++ parity: test-suite/inflationcapfloor.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.instruments.yoy_inflation_capfloor import (
    YoYInflationCap,
    YoYInflationCapFloor,
    YoYInflationCollar,
)
from pquantlib.pricingengines.inflation.yoy_inflation_capfloor_engine import YoYInflationBlackCapFloorEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from tests.cpp_suite.bonds._tools import Checks
from tests.cpp_suite.inflation_credit._yoy_market import ENGINES, LENGTHS, VOLATILITIES, YoYMarket
from tests.cpp_suite.utilities import relative_error


def _sum_of_optionlets(option: YoYInflationCapFloor, market: YoYMarket, volatility: float, which: int) -> float:
    total = 0.0
    for i in range(len(option.yoy_leg())):
        optionlet = option.optionlet(i)
        optionlet.set_pricing_engine(market.engine(volatility, which))
        total += optionlet.npv()
    return total


@pytest.mark.parametrize("which", range(len(ENGINES)))
def test_consistency(which: int) -> None:
    """A collar is a cap less a floor, and each of them is the sum of its optionlets.

    In C++ the optionlets are only added up after the first of the two has already failed.
    """
    market = YoYMarket()
    rates = (0.01, 0.025, 0.029, 0.03, 0.031, 0.035, 0.07)
    with Checks() as check:
        for length in LENGTHS:
            leg = market.leg_builder(market.evaluation_date, length).build()
            for volatility in VOLATILITIES:
                context = f"{length} years, volatility {volatility}"
                caps = [market.cap(leg, rate, volatility, which) for rate in rates]
                floors = [market.floor(leg, rate, volatility, which) for rate in rates]
                for option in (*caps, *floors):
                    optionlets = _sum_of_optionlets(option, market, volatility, which)
                    check.close(optionlets, option.npv(), 1e-6, "optionlets", option.type(), context)
                for cap, cap_rate in zip(caps, rates, strict=True):
                    for floor, floor_rate in zip(floors, rates, strict=True):
                        collar = YoYInflationCollar(leg, [cap_rate], [floor_rate])
                        collar.set_pricing_engine(market.engine(volatility, which))
                        check.close(
                            collar.npv(), cap.npv() - floor.npv(), 1e-6, "collar", cap_rate, floor_rate, context
                        )
                        if cap is caps[-1]:  # with all of them the test would take four times as long
                            optionlets = _sum_of_optionlets(collar, market, volatility, which)
                            check.close(optionlets, collar.npv(), 1e-6, "collarlets", floor_rate, context)


@pytest.mark.parametrize("which", range(len(ENGINES)))
def test_parity(which: int) -> None:
    """A cap less a floor is a swap, whatever the model.

    A nominal cap has no first caplet because its rate is already fixed at the start. Year-on-year inflation is fixed at
    the end of each period, so here the first optionlet counts and the parity holds for the usual instruments.
    """
    market = YoYMarket()
    with Checks() as check:
        for length in LENGTHS:
            leg = market.leg_builder(market.evaluation_date, length).build()
            for strike in (0.0, 0.025, 0.029, 0.03, 0.031, 0.035, 0.07):
                swap = market.swap(length, strike)
                for volatility in VOLATILITIES:
                    cap = market.cap(leg, strike, volatility, which)
                    floor = market.floor(leg, strike, volatility, which)
                    check.close(
                        cap.npv() - floor.npv(), swap.npv(), 1.0e-6, f"{length} years", strike, volatility
                    )


def test_volatility_quote_observability() -> None:
    market = YoYMarket()
    quote = SimpleQuote(0.01)
    cap = YoYInflationCap(market.leg_builder(market.evaluation_date, 2).build(), [0.0295])
    cap.set_pricing_engine(
        YoYInflationBlackCapFloorEngine(market.index, market.volatility(quote), market.nominal_curve)
    )
    quoted = cap.npv()
    quote.set_value(0.02)
    moved = cap.npv()
    assert moved != quoted

    fixed = market.cap(market.leg_builder(market.evaluation_date, 2).build(), 0.0295, 0.02, 0)
    expected = fixed.npv()
    assert relative_error(moved, expected, expected) < 1.0e-10, (moved, expected)


def test_cached_value() -> None:
    """Close to at the money."""
    market = YoYMarket()
    leg = market.leg_builder(market.evaluation_date, 2).build()
    with Checks() as check:
        for which, cached_cap, cached_floor, tolerance in (
            (0, 219.452, 314.641, 0.02),
            (1, 9114.61, 9209.8, 0.22),
            (2, 8852.4, 8947.59, 0.22),
        ):
            cap = market.cap(leg, 0.0295, 0.01, which).npv()
            floor = market.floor(leg, 0.0295, 0.01, which).npv()
            check.that(abs(cap - cached_cap) < tolerance, "cap", which, cap, cached_cap)
            check.that(abs(floor - cached_floor) < tolerance, "floor", which, floor, cached_floor)
