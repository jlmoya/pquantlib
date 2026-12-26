"""Swaps whose floating coupons have several resets.

# C++ parity: test-suite/multipleresetsswap.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor3M
from pquantlib.instruments.make_multiple_resets_swap import MakeMultipleResetsSwap
from pquantlib.instruments.multiple_resets_swap import MultipleResetsSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.math.interpolations.log_interpolation import LogLinear
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.multiple_resets_swap_rate_helper import MultipleResetsSwapRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate


class _CommonVars:
    """Flat 5% curve, 3M Euribor, 2 resets per semiannual coupon."""

    def __init__(self) -> None:
        self.calendar = TARGET()
        self.today = self.calendar.adjust(Date.from_ymd(15, Month.January, 2024))
        ObservableSettings().evaluation_date = self.today
        self.day_count = Actual365Fixed()
        self.term_structure = flat_rate(0.05, self.day_count, self.today)
        self.euribor3m = Euribor3M(self.term_structure)
        self.euribor3m.add_fixing(Date.from_ymd(11, Month.January, 2024), 0.05)

    def make_swap(self, fixed_rate: float, method: RateAveraging = RateAveraging.Compound) -> MultipleResetsSwap:
        return (
            MakeMultipleResetsSwap(Period(2, TimeUnit.Years), self.euribor3m, 2)
            .with_fixed_rate(fixed_rate)
            .with_settlement_days(0)
            .with_nominal(1.0e6)
            .with_averaging_method(method)
            .build()
        )


def test_fair_rate() -> None:
    common = _CommonVars()
    swap = common.make_swap(0.06)

    # a swap at the fair rate is worth nothing
    fair_swap = common.make_swap(swap.fair_rate())
    assert abs(fair_swap.npv()) < 1.0e-8

    npv_check = swap.fixed_leg_npv() + swap.floating_leg_npv()
    assert abs(npv_check - swap.npv()) < 1.0e-10

    # without a fixed rate the swap gets the fair one
    auto_fair = (
        MakeMultipleResetsSwap(Period(2, TimeUnit.Years), common.euribor3m, 2)
        .with_settlement_days(0)
        .with_nominal(1.0e6)
        .build()
    )
    assert abs(auto_fair.npv()) < 1.0e-8


def test_consistency_with_leg() -> None:
    common = _CommonVars()
    for swap_type in (SwapType.Payer, SwapType.Receiver):
        swap = (
            MakeMultipleResetsSwap(Period(2, TimeUnit.Years), common.euribor3m, 2)
            .with_fixed_rate(0.05)
            .with_settlement_days(0)
            .with_nominal(1.0e6)
            .with_type(swap_type)
            .build()
        )
        leg_sum = swap.fixed_leg_npv() + swap.floating_leg_npv()
        assert abs(leg_sum - swap.npv()) < 1.0e-10, swap_type


def test_averaging_vs_compounding() -> None:
    common = _CommonVars()
    compound = common.make_swap(0.05, RateAveraging.Compound)
    average = common.make_swap(0.05, RateAveraging.Simple)
    assert abs(compound.fair_rate() - average.fair_rate()) > 1.0e-10


def test_rate_helper() -> None:
    """A flat 5% input gives a flat 5% curve."""
    common = _CommonVars()
    input_rate = 0.05
    tenors = [Period(n, TimeUnit.Years) for n in (1, 2, 3)]
    helpers = [MultipleResetsSwapRateHelper(0, t, SimpleQuote(input_rate), common.euribor3m, 2) for t in tenors]
    curve = PiecewiseYieldCurve(Discount, common.today, helpers, common.day_count, interpolator=LogLinear())
    index_on_curve = Euribor3M(curve)

    failures: list[str] = []
    for tenor in tenors:
        check = (
            MakeMultipleResetsSwap(tenor, index_on_curve, 2)
            .with_fixed_rate(0.0)
            .with_settlement_days(0)
            .with_nominal(1.0e6)
            .with_discounting_term_structure(curve)
            .build()
        )
        implied = check.fair_rate()
        if abs(implied - input_rate) >= 1.0e-6:
            failures.append(f"{tenor}: {implied}, expected {input_rate}")
    assert failures == []
