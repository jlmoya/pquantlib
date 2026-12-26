"""A curve that stands for another one.

# C++ parity: RelinkableHandle<YieldTermStructure> of ql/handle.hpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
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
