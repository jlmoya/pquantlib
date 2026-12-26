"""A curve that stands for another one.

# C++ parity: RelinkableHandle<YieldTermStructure> of ql/handle.hpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.ibor.cdi import Cdi
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.forward_rate_agreement import ForwardRateAgreement
from pquantlib.instruments.make_ois import MakeOIS
from pquantlib.instruments.make_swaption import MakeSwaption
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.position import PositionType
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.processes.g2_forward_process import G2ForwardProcess
from pquantlib.processes.g2_process import G2Process
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure, linked
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.termstructures.yield_.interpolated_spread_discount_curve import InterpolatedSpreadDiscountCurve
from pquantlib.termstructures.yield_.piecewise_forward_spreaded_term_structure import (
    PiecewiseForwardSpreadedTermStructure,
)
from pquantlib.termstructures.yield_.piecewise_zero_spreaded_term_structure import (
    PiecewiseZeroSpreadedTermStructure,
)
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import Flag

_TODAY = Date.from_ymd(16, Month.September, 2015)
_LATER = Date.from_ymd(16, Month.September, 2025)


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual360())


def test_empty_until_it_is_linked() -> None:
    link = RelinkableYieldTermStructure()
    assert link.empty()
    assert linked(link) is None
    with pytest.raises(LibraryException, match="empty Handle cannot be dereferenced"):
        link.discount(1.0)

    curve = _flat(0.02)
    link.link_to(curve)
    assert linked(link) is link
    assert link.current_link() is curve
    assert link.discount(_LATER) == curve.discount(_LATER)

    link.reset()
    assert link.empty()


def test_tells_of_another_curve_and_of_what_the_curve_says() -> None:
    link = RelinkableYieldTermStructure()
    flag = Flag()
    link.register_with(flag)

    quote = SimpleQuote(0.02)
    curve = FlatForward(_TODAY, quote, Actual360())
    link.link_to(curve)
    assert flag.is_up()

    flag.lower()
    link.link_to(curve)
    assert not flag.is_up()
    quote.set_value(0.03)
    assert flag.is_up()

    flag.lower()
    link.link_to(curve, register_as_observer=False)
    assert flag.is_up()
    flag.lower()
    quote.set_value(0.04)
    assert not flag.is_up()


def test_keeps_the_jumps_of_the_curve() -> None:
    jump_date = _TODAY + 100
    curve = InterpolatedDiscountCurve(
        [_TODAY, _LATER], [1.0, 0.8], Actual360(), jumps=[SimpleQuote(0.9)], jump_dates=[jump_date]
    )
    link = RelinkableYieldTermStructure(curve)
    after = jump_date + 30
    assert link.discount(after) == curve.discount(after)
    assert link.zero_rate(after, Compounding.Continuous).rate() == curve.zero_rate(after, Compounding.Continuous).rate()


def test_spreaded_curves_can_be_built_before_their_base_curve() -> None:
    base = _flat(0.02)
    link = RelinkableYieldTermStructure()
    dates = [_TODAY, _LATER]
    spreads = [SimpleQuote(0.001), SimpleQuote(0.002)]
    pairs = [
        (
            InterpolatedSpreadDiscountCurve(link, dates, [1.0, 0.9]),
            InterpolatedSpreadDiscountCurve(base, dates, [1.0, 0.9]),
        ),
        (
            PiecewiseForwardSpreadedTermStructure(link, spreads, dates),
            PiecewiseForwardSpreadedTermStructure(base, spreads, dates),
        ),
        (
            PiecewiseZeroSpreadedTermStructure(link, spreads, dates),
            PiecewiseZeroSpreadedTermStructure(base, spreads, dates),
        ),
    ]
    link.link_to(base)
    for late, early in pairs:
        assert late.discount(3.0) == early.discount(3.0)


_FIVE_YEARS = Period(5, TimeUnit.Years)


def _ibor_coupon_rate(curve: RelinkableYieldTermStructure | None) -> float:
    coupon = IborCoupon(_LATER + 180, 1.0, _LATER, _LATER + 180, 2, Euribor6M(curve))
    coupon.set_pricer(BlackIborCouponPricer())
    return coupon.rate()


_USES: dict[str, Callable[[RelinkableYieldTermStructure | None], object]] = {
    "ibor": lambda curve: Euribor6M(curve).fixing(_LATER),
    "cdi": lambda curve: Cdi(curve).fixing(_LATER),
    "bma": lambda curve: BMAIndex(curve).fixing(Date.from_ymd(17, Month.September, 2025)),
    "ibor coupon": _ibor_coupon_rate,
    "overnight coupon": lambda curve: (
        OvernightIndexedCoupon(_LATER + 180, 1.0, _LATER, _LATER + 180, Sofr(curve)).rate()
    ),
    "swap": lambda curve: MakeVanillaSwap(_FIVE_YEARS, Euribor6M(curve)).build(),
    "ois": lambda curve: MakeOIS(_FIVE_YEARS, Sofr(curve)).build(),
    "swaption": lambda curve: MakeSwaption(EuriborSwapIsdaFixA(_FIVE_YEARS, curve), _FIVE_YEARS).build(),
}


@pytest.mark.parametrize("use", _USES)
@pytest.mark.parametrize("given", [None, RelinkableYieldTermStructure()], ids=["no curve", "empty link"])
def test_an_index_says_that_its_curve_is_missing(use: str, given: RelinkableYieldTermStructure | None) -> None:
    with pytest.raises(LibraryException, match="null term structure set to this instance of "):
        _USES[use](given)


def test_a_past_coupon_needs_no_curve() -> None:
    index = Euribor6M(RelinkableYieldTermStructure())
    fixing_date = index.fixing_calendar().advance(_TODAY, -20, TimeUnit.Days)
    index.add_fixing(fixing_date, 0.01)
    start = index.value_date(fixing_date)
    end = index.maturity_date(start)
    coupon = IborCoupon(end, 1.0, start, end, 2, index)
    coupon.set_pricer(BlackIborCouponPricer())
    assert coupon.rate() == 0.01


def _agreement_value(curve: RelinkableYieldTermStructure | None) -> float:
    index = Euribor6M(_flat(0.02))
    start = index.fixing_calendar().advance(_TODAY, 6, TimeUnit.Months)
    return ForwardRateAgreement(index, start, PositionType.Long, 0.01, 100.0, discount_curve=curve).npv()


def _gsr_values(curve: RelinkableYieldTermStructure | None) -> list[float]:
    model = Gsr(_flat(0.02), [], [0.01], 0.05, 30.0)
    return [model.numeraire(1.0, 0.5, curve), model.zerobond(5.0, 1.0, 0.5, curve), model.zerobond(5.0, 0.0, 0.0, curve)]


def _g2_values(curve: RelinkableYieldTermStructure | None) -> list[float]:
    process = G2Process(0.1, 0.01, 0.2, 0.02, -0.5, curve)
    forward = G2ForwardProcess(0.1, 0.01, 0.2, 0.02, -0.5, curve)
    forward.set_forward_measure_time(10.0)
    values = [process.x0()]
    for each in (process, forward):
        start = each.initial_values()
        values += [*start, *each.drift(1.0, start), *each.expectation(1.0, start, 0.5)]
    return values


@pytest.mark.parametrize("values", [_agreement_value, _gsr_values, _g2_values])
def test_an_empty_link_is_as_good_as_no_curve(
    values: Callable[[RelinkableYieldTermStructure | None], float | list[float]],
) -> None:
    assert values(RelinkableYieldTermStructure()) == values(None)


def test_a_swap_engine_says_that_its_curve_is_missing() -> None:
    swap = MakeVanillaSwap(_FIVE_YEARS, Euribor6M(_flat(0.02)), 0.01).build()
    swap.set_pricing_engine(DiscountingSwapEngine(RelinkableYieldTermStructure()))
    with pytest.raises(LibraryException, match="discounting term structure handle is empty"):
        swap.npv()


def test_a_model_needs_a_curve_from_the_start() -> None:
    with pytest.raises(LibraryException, match="yield term structure handle is empty"):
        Gsr(RelinkableYieldTermStructure(), [], [0.01], 0.05, 30.0)
