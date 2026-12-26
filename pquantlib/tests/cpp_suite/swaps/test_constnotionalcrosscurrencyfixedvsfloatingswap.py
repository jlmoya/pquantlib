"""Cross-currency swap of a fixed against a floating rate with constant notionals.

# C++ parity: test-suite/constnotionalcrosscurrencyfixedvsfloatingswap.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import TRYCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.instruments.const_notional_cross_currency_fixed_vs_floating_swap import (
    ConstNotionalCrossCurrencyFixedVsFloatingSwap,
)
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.turkey import Turkey
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.swaps.cross_currency_curves import (
    try_discount_curve,
    usd_discount_curve,
    usd_projection_curve,
)


def _make_swap(spot_fx: float, rate: float, spread: float) -> ConstNotionalCrossCurrencyFixedVsFloatingSwap:
    usd_nominal = 10000000.0
    pay_convention = BusinessDayConvention.Following
    pay_lag = 0
    calendar = JointCalendar([UnitedStates(UnitedStates.Market.Settlement), UnitedKingdom(), Turkey()])

    reference_date = calendar.adjust(ObservableSettings().evaluation_date_or_today())
    start = calendar.advance(reference_date, 2, TimeUnit.Days)
    end = start + Period(5, TimeUnit.Years)

    def schedule(tenor: Period) -> Schedule:
        return Schedule.from_rule(
            start,
            end,
            tenor,
            calendar,
            BusinessDayConvention.ModifiedFollowing,
            BusinessDayConvention.ModifiedFollowing,
            DateGeneration.Backward,
            False,
        )

    return ConstNotionalCrossCurrencyFixedVsFloatingSwap(
        SwapType.Payer,
        usd_nominal * spot_fx,
        TRYCurrency(),
        schedule(Period(1, TimeUnit.Years)),
        rate,
        Actual360(),
        pay_convention,
        pay_lag,
        calendar,
        usd_nominal,
        USDCurrency(),
        schedule(Period(3, TimeUnit.Months)),
        USDLibor(Period(3, TimeUnit.Months), usd_projection_curve()),
        spread,
        pay_convention,
        pay_lag,
        calendar,
    )


@pytest.mark.parametrize("at_par", [True, False])
def test_fix_float_xccy_swap_pricing(at_par: bool) -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(11, Month.September, 2018)
    if at_par:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()

    spot_fx = 6.4304
    swap = _make_swap(spot_fx, 0.249, 0.0)
    swap.set_pricing_engine(
        DiscountingConstNotionalCrossCurrencySwapEngine(
            USDCurrency(), usd_discount_curve(), TRYCurrency(), try_discount_curve(), SimpleQuote(1.0 / spot_fx)
        )
    )

    tolerance = 0.01
    failures: list[str] = []
    pay_leg_npv, pay_leg_bps = -12286.45, -2628.39
    rec_leg_npv, rec_leg_bps = 142064.36 if at_par else 142054.44, 4735.03
    for what, calculated, expected, limit in (
        ("NPV", swap.npv(), 129777.91 if at_par else 129767.99, tolerance),
        ("leg 0 NPV", swap.leg_npv(0), pay_leg_npv, tolerance),
        ("leg 0 BPS", swap.leg_bps(0), pay_leg_bps, tolerance),
        ("leg 0 NPV in TRY", swap.in_ccy_leg_npv(0), pay_leg_npv * spot_fx, tolerance * spot_fx),
        ("leg 0 BPS in TRY", swap.in_ccy_leg_bps(0), pay_leg_bps * spot_fx, tolerance * spot_fx),
        ("leg 1 NPV", swap.leg_npv(1), rec_leg_npv, tolerance),
        ("leg 1 BPS", swap.leg_bps(1), rec_leg_bps, tolerance),
        ("leg 1 NPV in USD", swap.in_ccy_leg_npv(1), rec_leg_npv, tolerance),
        ("leg 1 BPS in USD", swap.in_ccy_leg_bps(1), rec_leg_bps, tolerance),
        ("fair rate", swap.fair_rate(), 0.253937551076 if at_par else 0.253937173908, 1e-10),
        ("fair spread", swap.fair_spread(), -0.002740802104 if at_par else -0.002740592739, 1e-10),
    ):
        if calculated is None or not abs(calculated - expected) <= limit:
            failures.append(f"{what}: {calculated}, expected {expected}")
    assert failures == []
