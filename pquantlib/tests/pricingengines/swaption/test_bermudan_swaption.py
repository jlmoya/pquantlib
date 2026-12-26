"""Bermudan swaptions with the G2 model, a case of C++'s test suite.

# C++ parity: test-suite/bermudanswaption.cpp (v1.44.1), testCachedG2Values.
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.fd_g2_swaption_engine import FdG2SwaptionEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit


@pytest.mark.slow
def test_cached_g2_values() -> None:
    """With coupons at par, the default of both libraries."""
    assert IborCoupon.Settings().using_at_par_coupons()
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.September, 2016)
    settlement = Date.from_ymd(19, Month.September, 2016)
    curve = FlatForward.from_rate(settlement, 0.04875825, Actual365Fixed())
    index = Euribor6M(curve)
    calendar = index.fixing_calendar()
    start = calendar.advance(settlement, 1, TimeUnit.Years)
    end = calendar.advance(start, 5, TimeUnit.Years)

    def schedule(frequency: Frequency, convention: BusinessDayConvention) -> Schedule:
        return Schedule.from_rule(
            start, end, Period.from_frequency(frequency), calendar, convention, convention, DateGeneration.Forward, False
        )

    fixed = schedule(Frequency.Annual, BusinessDayConvention.Unadjusted)
    floating = schedule(Frequency.Semiannual, BusinessDayConvention.ModifiedFollowing)

    def make_swap(rate: float) -> VanillaSwap:
        swap = VanillaSwap(
            SwapType.Payer, 1000.0, fixed, rate, Thirty360(Convention.BondBasis), floating, index, 0.0, index.day_counter()
        )
        swap.set_pricing_engine(DiscountingSwapEngine(curve))
        return swap

    atm_rate = make_swap(0.0).fair_rate()
    model = G2(curve, 0.1, 0.01, 0.2, 0.013, -0.5)
    fdm_engine = FdG2SwaptionEngine(model, 50, 75, 75, 0, 1e-3)
    tree_engine = TreeSwaptionEngine(model, 50)
    expected_fdm = [103.227, 54.6502, 20.0469, 5.26924, 1.07093]
    expected_tree = [103.248, 54.6726, 20.1685, 5.44118, 1.12737]
    for i, s in enumerate([0.5, 0.75, 1.0, 1.25, 1.5]):
        swap = make_swap(s * atm_rate)
        dates: list[Date] = []
        for cash_flow in swap.fixed_leg():
            assert isinstance(cash_flow, Coupon)
            dates.append(cash_flow.accrual_start_date())
        swaption = Swaption(swap, BermudanExercise(dates))
        swaption.set_pricing_engine(fdm_engine)
        assert abs(swaption.npv() - expected_fdm[i]) <= 0.005
        swaption.set_pricing_engine(tree_engine)
        assert abs(swaption.npv() - expected_tree[i]) <= 0.005
