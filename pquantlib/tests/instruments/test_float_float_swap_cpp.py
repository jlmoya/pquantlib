"""Cases of the C++ test suite for float-float swaps.

# C++ parity: test-suite/floatfloatswap.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.float_float_swap import FloatFloatSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_TYPES = [SwapType.Payer, SwapType.Receiver]
_SPREADS = [-0.002, 0.0, 0.002, 0.005]
_TOLERANCE = 1.0e-10


class _CommonVars:
    """# C++ parity: ``CommonVars`` (floatfloatswap.cpp:41-94)."""

    def __init__(self, nominal: float = 100.0) -> None:
        self.nominal = nominal
        self.calendar = TARGET()
        today = self.calendar.adjust(ObservableSettings().evaluation_date_or_today())
        self.settlement = self.calendar.advance(today, 2, TimeUnit.Days)
        self.curve = FlatForward.from_rate(self.settlement, 0.05, Actual365Fixed())
        self.index1 = Euribor(Period(3, TimeUnit.Months), self.curve)
        self.index2 = Euribor(Period(6, TimeUnit.Months), self.curve)

    def make_swap(self, type_: SwapType, spread1: float, spread2: float, years: int = 10) -> FloatFloatSwap:
        modified = BusinessDayConvention.ModifiedFollowing
        maturity = self.calendar.advance(self.settlement, years, TimeUnit.Years, modified)
        schedule1, schedule2 = (
            Schedule.from_rule(
                self.settlement,
                maturity,
                index.tenor(),
                self.calendar,
                modified,
                modified,
                DateGeneration.Forward,
                False,
            )
            for index in (self.index1, self.index2)
        )
        swap = FloatFloatSwap(
            type_,
            self.nominal,
            self.nominal,
            schedule1,
            self.index1,
            self.index1.day_counter(),
            schedule2,
            self.index2,
            self.index2.day_counter(),
            spread1=spread1,
            spread2=spread2,
        )
        swap.set_pricing_engine(DiscountingSwapEngine(self.curve))
        pricer = BlackIborCouponPricer()
        set_coupon_pricer(swap.leg1(), pricer)
        set_coupon_pricer(swap.leg2(), pricer)
        return swap


@pytest.mark.parametrize("type_", _TYPES)
@pytest.mark.parametrize("spread2", _SPREADS)
def test_fair_spread1(type_: SwapType, spread2: float) -> None:
    v = _CommonVars()
    fair = v.make_swap(type_, 0.0, spread2).fair_spread1()
    assert abs(v.make_swap(type_, fair, spread2).npv()) <= _TOLERANCE


@pytest.mark.parametrize("type_", _TYPES)
@pytest.mark.parametrize("spread1", _SPREADS)
def test_fair_spread2(type_: SwapType, spread1: float) -> None:
    v = _CommonVars()
    fair = v.make_swap(type_, spread1, 0.0).fair_spread2()
    assert abs(v.make_swap(type_, spread1, fair).npv()) <= _TOLERANCE


def test_payer_receiver_symmetry() -> None:
    v = _CommonVars()
    payer, receiver = (v.make_swap(t, 0.001, 0.003) for t in _TYPES)
    assert abs(payer.npv() + receiver.npv()) <= _TOLERANCE


def test_fair_spread_payer_receiver_consistency() -> None:
    v = _CommonVars()
    payer, receiver = (v.make_swap(t, 0.0, 0.002) for t in _TYPES)
    assert __import__('tolspy3').under((payer.fair_spread1()), (receiver.fair_spread1()), (_TOLERANCE), False, 'pquantlib/tests/instruments/test_float_float_swap_cpp.py:104')
    payer, receiver = (v.make_swap(t, 0.002, 0.0) for t in _TYPES)
    assert __import__('tolspy3').under((payer.fair_spread2()), (receiver.fair_spread2()), (_TOLERANCE), False, 'pquantlib/tests/instruments/test_float_float_swap_cpp.py:106')


def test_zero_bps_fair_spread() -> None:
    swap = _CommonVars(nominal=0.0).make_swap(SwapType.Payer, 0.0, 0.0)
    assert not swap.is_expired()
    assert swap.leg_bps(0) == 0.0
    assert swap.leg_bps(1) == 0.0
    with pytest.raises(LibraryException, match="fair spread 1 not available"):
        swap.fair_spread1()
    with pytest.raises(LibraryException, match="fair spread 2 not available"):
        swap.fair_spread2()


def test_expired_swap_fair_spread() -> None:
    v = _CommonVars()
    swap = v.make_swap(SwapType.Payer, 0.0, 0.0, 10)
    ObservableSettings().evaluation_date = v.settlement + Period(20, TimeUnit.Years)
    assert swap.is_expired()
    with pytest.raises(LibraryException, match="fair spread 1 not available"):
        swap.fair_spread1()
    with pytest.raises(LibraryException, match="fair spread 2 not available"):
        swap.fair_spread2()
