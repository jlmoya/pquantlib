"""Dates and implied quotes of the two basis-swap rate helpers.

C++ probe: migration-harness/cpp/probes/java/experimental/termstructures/basis_swap_rate_helpers_probe.cpp.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.termstructures.basis_swap_rate_helpers import (
    IborIborBasisSwapRateHelper,
    OvernightIborBasisSwapRateHelper,
)
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/experimental/termstructures/basis/swap/rate/helpers")["cases"]
_TODAY = Date.from_ymd(28, Month.January, 2026)
_CALENDAR = UnitedStates(UnitedStates.Market.GovernmentBond)

type _Helper = IborIborBasisSwapRateHelper | OvernightIborBasisSwapRateHelper


def _cases(kind: str) -> list[Any]:
    return [pytest.param(c, id=c["name"]) for c in _CASES if c["name"].startswith(kind + "/")]


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _curve(r1: float, r2: float, r3: float) -> InterpolatedZeroCurve:
    years = [_TODAY, _TODAY + Period(3, TimeUnit.Years), _TODAY + Period(40, TimeUnit.Years)]
    return InterpolatedZeroCurve(years, [r1, r2, r3], Actual365Fixed())


def _make(
    inputs: dict[str, Any], known: YieldTermStructureProtocol, discount: YieldTermStructureProtocol | None
) -> _Helper:
    terms = (
        SimpleQuote(0.0010),
        _months(inputs["months"]),
        2,
        _CALENDAR,
        BusinessDayConvention.ModifiedFollowing,
        inputs["end_of_month"],
    )
    if inputs["kind"] == "overnight_ibor":
        return OvernightIborBasisSwapRateHelper(*terms, Sofr(known), USDLibor(_months(6)), discount)
    assert discount is not None
    bootstrap_base = inputs["kind"] == "ibor_ibor_base"
    return IborIborBasisSwapRateHelper(
        *terms,
        USDLibor(_months(3), None if bootstrap_base else known),
        USDLibor(_months(6), known if bootstrap_base else None),
        discount,
        bootstrap_base,
    )


def _dates(h: _Helper) -> list[int]:
    dates = [h.earliest_date(), h.maturity_date(), h.latest_relevant_date(), h.pillar_date(), h.latest_date()]
    return [d.serial_number() for d in dates]


@pytest.mark.parametrize("case", _cases("dates"))
def test_dates(case: dict[str, Any]) -> None:
    differences: list[str] = []
    moving: _Helper | None = None
    for row in case["expected"]["rows"]:
        today, *expected = (int(x) for x in row.split())
        ObservableSettings().evaluation_date = Date(today)
        flat = FlatForward.from_rate(Date(today), 0.02, Actual365Fixed())
        actual = _dates(_make(case["inputs"], flat, flat))
        if moving is None:
            moving = _make(case["inputs"], flat, flat)
        # the first helper follows the evaluation date
        if actual != expected or _dates(moving) != expected:
            differences.append(f"{today}: new {actual}, moved {_dates(moving)}, C++ {expected}")
    assert len(case["expected"]["rows"]) == 244
    assert not differences, f"{len(differences)} differences, first {differences[0]}"


@pytest.mark.parametrize("case", _cases("quote"))
def test_implied_quote(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    ObservableSettings().evaluation_date = _TODAY
    if inputs["par"]:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    discount = _curve(0.050, 0.060, 0.070) if inputs["external_discount"] else None
    helper = _make(inputs, _curve(0.010, 0.025, 0.040), discount)
    helper.set_term_structure(_curve(0.012, 0.030, 0.043))
    tolerance.tight(helper.implied_quote(), case["expected"]["implied_quote"])


def test_the_reference_is_complete() -> None:
    assert len(_cases("dates")) + len(_cases("quote")) == len(_CASES) == 56
