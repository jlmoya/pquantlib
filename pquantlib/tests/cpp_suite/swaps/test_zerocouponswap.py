"""Swaps of one fixed payment against one compounded floating payment.

# C++ parity: test-suite/zerocouponswap.cpp (v1.44.1).
"""

from __future__ import annotations

import math

import pytest

from pquantlib.cashflows.multiple_resets_coupon import CompoundingMultipleResetsPricer, MultipleResetsCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.zero_coupon_swap import ZeroCouponSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

_TOLERANCE = 1.0e-8


class _CommonVars:
    def __init__(self) -> None:
        self.settlement_days = 2
        self.payment_delay = 1
        self.calendar = TARGET()
        self.day_count = Actual365Fixed()
        self.business_convention = BusinessDayConvention.ModifiedFollowing
        self.base_nominal = 1.0e6
        self.final_payment = 1.2e6

        self.today = self.calendar.adjust(Date.from_ymd(15, Month.March, 2021))
        ObservableSettings().evaluation_date = self.today
        self.settlement = self.calendar.advance(self.today, self.settlement_days, TimeUnit.Days)

        self.curve = flat_rate(0.007, self.day_count, self.settlement)
        self.euribor = Euribor6M(self.curve)
        self.euribor.add_fixing(Date.from_ymd(10, Month.February, 2021), 0.0085)
        self.discount_engine = DiscountingSwapEngine(self.curve)

    def payment_date(self, end: Date) -> Date:
        return self.calendar.advance(end, self.payment_delay, TimeUnit.Days, self.business_convention)

    def create_multiple_resets_coupon(self, start: Date, end: Date) -> MultipleResetsCoupon:
        schedule = (
            MakeSchedule()
            .from_date(start)
            .to(end)
            .with_tenor(self.euribor.tenor())
            .with_calendar(self.euribor.fixing_calendar())
            .build()
        )
        coupon = MultipleResetsCoupon(
            self.payment_date(end), self.base_nominal, schedule, self.settlement_days, self.euribor
        )
        coupon.set_pricer(CompoundingMultipleResetsPricer())
        return coupon

    def create_zc_swap(
        self,
        swap_type: SwapType,
        start: Date,
        end: Date,
        final_payment: float | None = None,
        base_nominal: float | None = None,
    ) -> ZeroCouponSwap:
        swap = ZeroCouponSwap(
            swap_type,
            self.base_nominal if base_nominal is None else base_nominal,
            start,
            end,
            self.final_payment if final_payment is None else final_payment,
            self.euribor,
            self.calendar,
            self.business_convention,
            self.payment_delay,
        )
        swap.set_pricing_engine(self.discount_engine)
        return swap

    def create_zc_swap_from_rate(self, start: Date, end: Date, fixed_rate: float) -> ZeroCouponSwap:
        swap = ZeroCouponSwap(
            SwapType.Receiver,
            self.base_nominal,
            start,
            end,
            fixed_rate,
            self.euribor,
            self.calendar,
            self.business_convention,
            self.payment_delay,
            fixed_day_counter=self.day_count,
        )
        swap.set_pricing_engine(self.discount_engine)
        return swap


_FEBRUARY_2021 = Date.from_ymd(12, Month.February, 2021)
_FEBRUARY_2041 = Date.from_ymd(12, Month.February, 2041)


@pytest.mark.parametrize(
    ("start", "end", "swap_type"),
    [
        pytest.param(_FEBRUARY_2021, _FEBRUARY_2041, SwapType.Receiver, id="ongoing"),
        pytest.param(Date.from_ymd(15, Month.April, 2021), _FEBRUARY_2041, SwapType.Payer, id="forward starting"),
        pytest.param(
            Date.from_ymd(12, Month.February, 2000),
            Date.from_ymd(12, Month.February, 2020),
            SwapType.Receiver,
            id="expired",
        ),
    ],
)
def test_instrument_valuation(start: Date, end: Date, swap_type: SwapType) -> None:
    common = _CommonVars()
    swap = common.create_zc_swap(swap_type, start, end)

    payment_date = common.payment_date(end)
    expired = payment_date < common.settlement
    discount_at_payment = 0.0 if expired else common.curve.discount(payment_date)
    expected_fixed = -int(swap_type) * discount_at_payment * common.final_payment
    coupon = common.create_multiple_resets_coupon(start, end)
    expected_float = 0.0 if expired else int(swap_type) * discount_at_payment * coupon.amount()

    assert abs(swap.npv() - (expected_float + expected_fixed)) <= _TOLERANCE
    assert abs(swap.fixed_leg_npv() - expected_fixed) <= _TOLERANCE
    assert abs(swap.floating_leg_npv() - expected_float) <= _TOLERANCE


_FAIR_CASES = [
    pytest.param(_FEBRUARY_2021, _FEBRUARY_2041, SwapType.Receiver, id="ongoing"),
    pytest.param(Date.from_ymd(17, Month.March, 2021), _FEBRUARY_2041, SwapType.Payer, id="spot starting"),
]


@pytest.mark.parametrize(("start", "end", "swap_type"), _FAIR_CASES)
def test_fair_fixed_payment(start: Date, end: Date, swap_type: SwapType) -> None:
    common = _CommonVars()
    fair_fixed_payment = common.create_zc_swap(swap_type, start, end).fair_fixed_payment()
    par_swap = common.create_zc_swap(swap_type, start, end, fair_fixed_payment)
    assert abs(par_swap.npv()) <= _TOLERANCE, fair_fixed_payment


@pytest.mark.parametrize(("start", "end", "swap_type"), _FAIR_CASES)
def test_fair_fixed_rate(start: Date, end: Date, swap_type: SwapType) -> None:
    common = _CommonVars()
    fair_fixed_rate = common.create_zc_swap(swap_type, start, end).fair_fixed_rate(common.day_count)
    par_swap = common.create_zc_swap_from_rate(start, end, fair_fixed_rate)
    assert abs(par_swap.npv()) <= _TOLERANCE, fair_fixed_rate


def test_fixed_payment_from_rate() -> None:
    common = _CommonVars()
    fixed_rate = 0.01
    swap = common.create_zc_swap_from_rate(_FEBRUARY_2021, _FEBRUARY_2041, fixed_rate)
    time = common.day_count.year_fraction(_FEBRUARY_2021, _FEBRUARY_2041)
    expected = swap.base_nominal() * (math.pow(1.0 + fixed_rate, time) - 1.0)
    assert abs(swap.fixed_payment() - expected) <= _TOLERANCE


def test_arguments_validation() -> None:
    common = _CommonVars()
    with pytest.raises(LibraryException, match="base nominal cannot be negative"):
        common.create_zc_swap(SwapType.Payer, _FEBRUARY_2021, _FEBRUARY_2041, 1.0e6, -1.0e6)
    with pytest.raises(LibraryException, match="later than or equal to maturity date"):
        common.create_zc_swap_from_rate(_FEBRUARY_2041, _FEBRUARY_2021, 0.01)


def test_expected_cash_flows_in_legs() -> None:
    common = _CommonVars()
    swap = common.create_zc_swap_from_rate(_FEBRUARY_2021, _FEBRUARY_2041, 0.01)
    fixed, floating = swap.fixed_leg()[0], swap.floating_leg()[0]
    payment_date = common.payment_date(_FEBRUARY_2041)
    coupon = common.create_multiple_resets_coupon(_FEBRUARY_2021, _FEBRUARY_2041)

    assert abs(fixed.amount() - swap.fixed_payment()) <= _TOLERANCE
    assert fixed.date() == payment_date
    assert abs(floating.amount() - coupon.amount()) <= _TOLERANCE
    assert floating.date() == payment_date
