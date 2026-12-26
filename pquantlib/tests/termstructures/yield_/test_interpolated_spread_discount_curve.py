"""Cross-validate ``InterpolatedSpreadDiscountCurve`` vs C++.

Probe key: "interpolated_spread_discount".
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.discount_spreaded_term_structure import (
    DiscountSpreadedTermStructure,
    SpreadDiscountCurve,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_spread_discount_curve import (
    InterpolatedSpreadDiscountCurve,
)
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month


@pytest.fixture(scope="module")
def cpp_ref() -> dict[str, Any]:
    return reference_reader.load("cluster/l2b")["interpolated_spread_discount"]


@pytest.fixture(scope="module")
def ref_date() -> Date:
    return Date.from_ymd(15, Month.June, 2026)


@pytest.fixture(scope="module")
def curve(ref_date: Date) -> InterpolatedSpreadDiscountCurve:
    base = FlatForward.from_rate(
        ref_date, 0.05, Actual360(), Compounding.Continuous, Frequency.Annual
    )
    sdates = [ref_date, ref_date + 182, ref_date + 365, ref_date + 730]
    sdfs = [1.0, 0.995, 0.985, 0.965]
    return InterpolatedSpreadDiscountCurve(base, sdates, sdfs)


def test_discount_at_nodes(curve: InterpolatedSpreadDiscountCurve, cpp_ref: dict[str, Any]) -> None:
    dates = curve.dates()
    tolerance.tight(curve.discount(dates[1]), cpp_ref["discount_at_node_ref_plus_182"])
    tolerance.tight(curve.discount(dates[2]), cpp_ref["discount_at_node_ref_plus_365"])
    tolerance.tight(curve.discount(dates[3]), cpp_ref["discount_at_node_ref_plus_730"])


def test_discount_intermediate(
    curve: InterpolatedSpreadDiscountCurve, cpp_ref: dict[str, Any]
) -> None:
    tolerance.tight(curve.discount(0.5), cpp_ref["discount_t0_5"])
    tolerance.tight(curve.discount(1.0), cpp_ref["discount_t1_0"])


def test_discount_extrap(curve: InterpolatedSpreadDiscountCurve, cpp_ref: dict[str, Any]) -> None:
    tolerance.tight(curve.discount(2.0, extrapolate=True), cpp_ref["discount_t2_0_extrap"])


def test_discount_spreaded_term_structure_alias() -> None:
    # Cluster-scope alias; SpreadDiscountCurve is the C++ canonical typedef.
    assert DiscountSpreadedTermStructure is InterpolatedSpreadDiscountCurve
    assert SpreadDiscountCurve is InterpolatedSpreadDiscountCurve


def test_spread_times_before_first_link_and_after_reset() -> None:
    today = Date.from_ymd(29, Month.January, 2025)
    base = RelinkableYieldTermStructure()
    dates = [today, today + 365]
    spread = InterpolatedSpreadDiscountCurve(base, dates, [1.0, 0.97])
    assert spread.times() == [0.0, 0.0]
    assert spread.nodes() == [(today, 1.0), (today + 365, 0.97)]
    with pytest.raises(LibraryException, match=r"^empty Handle cannot be dereferenced$"):
        spread.discount(today + 180)
    for rate, discount in [(0.03, 0.97062459767377429), (0.07, 0.95166563751716582)]:
        base.link_to(FlatForward(today, rate, Actual365Fixed()))
        assert spread.times() == [0.0, 1.0]
        tolerance.tight(spread.discount(today + 180), discount)
        base.reset()
        assert spread.times() == [0.0, 1.0]


@pytest.mark.parametrize("linked", [False, True])
def test_rejected_spread_does_not_observe_later_links(linked: bool) -> None:
    today = Date.from_ymd(29, Month.January, 2025)
    base = RelinkableYieldTermStructure()
    if linked:
        base.link_to(FlatForward(today + 1, 0.03, Actual365Fixed()))
    discounts = [1.0, 0.97 if linked else -0.97]
    reason = "the first date should be the same as in the original curve" if linked else "negative discount"
    with pytest.raises(LibraryException, match=reason) as rejected:
        InterpolatedSpreadDiscountCurve(base, [today, today + 365], discounts)

    # Retain the traceback, so garbage collection cannot hide a leaked subscription.
    assert rejected.value is not None
    assert base.observers() == []
    base.link_to(FlatForward(today + 2, 0.04, Actual365Fixed()))
    assert base.reference_date() == today + 2
