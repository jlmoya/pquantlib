"""Dates, coupons, implied quotes and messages of the three basis-swap rate helpers.

C++ probe: migration-harness/cpp/probes/java/experimental/termstructures/basis_swap_rate_helpers_probe.cpp.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.termstructures.basis_swap_rate_helpers import (
    IborIborBasisSwapRateHelper,
    OvernightIborBasisSwapRateHelper,
    OvernightOvernightBasisSwapRateHelper,
)
from pquantlib.indexes.ibor.fed_funds import FedFunds
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.instruments.swap import Leg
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
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/experimental/termstructures/basis/swap/rate/helpers")["cases"]
_TODAY = Date.from_ymd(28, Month.January, 2026)
_CALENDAR = UnitedStates(UnitedStates.Market.GovernmentBond)

type _Helper = (
    IborIborBasisSwapRateHelper | OvernightIborBasisSwapRateHelper | OvernightOvernightBasisSwapRateHelper
)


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


def _stubs(convention: str, curve: YieldTermStructureProtocol) -> StubIndexSelection:
    if not convention:
        return StubIndexSelection()
    conventions = StubIndexSelection.Convention
    return StubIndexSelection(
        conventions.ClosestIndex if convention == "closest" else conventions.Interpolated,
        [USDLibor(_months(n), curve) for n in (1, 3, 6)],
    )


def _averaging(simple: bool) -> RateAveraging:
    return RateAveraging.Simple if simple else RateAveraging.Compound


def _build(
    inputs: dict[str, Any], known: YieldTermStructureProtocol, discount: YieldTermStructureProtocol
) -> _Helper:
    """Pass the arguments in the order of the C++ constructors."""
    base_curve, other_curve = (None, known) if inputs["bootstrap_base"] else (known, None)
    stubs, bad_stubs = _stubs(inputs["stub"], known), _stubs(inputs["bad_stub"], known)
    frequency = None if inputs["frequency"] is None else Frequency(inputs["frequency"])
    rule, lag = DateGeneration(inputs["rule"]), inputs["payment_lag"]
    terms = (
        SimpleQuote(0.0010),
        _months(inputs["months"]),
        2,
        _CALENDAR,
        BusinessDayConvention.ModifiedFollowing,
        inputs["end_of_month"],
    )
    discounting = (discount if inputs["external_discount"] else None, inputs["bootstrap_base"])
    no_base, no_other = inputs["null"] == "base", inputs["null"] == "other"
    if inputs["kind"] == "ibor_ibor":
        return IborIborBasisSwapRateHelper(
            *terms,
            None if no_base else USDLibor(_months(3), base_curve),
            None if no_other else USDLibor(_months(6), other_curve),
            *discounting,
            inputs["indexed"],
            rule,
            lag,
            *((bad_stubs, stubs) if inputs["bootstrap_base"] else (stubs, bad_stubs)),
        )
    if inputs["kind"] == "overnight_ibor":
        return OvernightIborBasisSwapRateHelper(
            *terms,
            None if no_base else Sofr(base_curve),
            None if no_other else USDLibor(_months(6), other_curve),
            *discounting,
            lag,
            frequency,
            inputs["indexed"],
            rule,
            _averaging(inputs["base_simple"]),
            inputs["telescopic"],
            inputs["on_ibor_leg"],
            stubs if inputs["bootstrap_base"] else bad_stubs,
        )
    return OvernightOvernightBasisSwapRateHelper(
        *terms,
        None if no_base else FedFunds(base_curve),
        None if no_other else Sofr(other_curve),
        *discounting,
        lag,
        Frequency.Annual if frequency is None else frequency,
        _averaging(inputs["base_simple"]),
        _averaging(inputs["other_simple"]),
        inputs["telescopic"],
        rule,
    )


def _coupons(leg: Leg) -> list[str]:
    rows: list[str] = []
    for cf in leg:
        assert isinstance(cf, Coupon)
        dates = [cf.accrual_start_date(), cf.accrual_end_date(), cf.date()]
        rows.append(" ".join(str(d.serial_number()) for d in dates))
    return rows


@pytest.mark.parametrize("case", _cases("options"))
def test_options(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    IborCoupon.Settings().create_at_par_coupons()
    expected = case["expected"]
    helper = _build(case["inputs"], _curve(0.010, 0.025, 0.040), _curve(0.050, 0.060, 0.070))
    helper.set_term_structure(_curve(0.012, 0.030, 0.043))
    assert _dates(helper) == [int(x) for x in expected["dates"].split()]
    assert _coupons(helper.swap().leg(0)) == expected["base_leg"]
    assert _coupons(helper.swap().leg(1)) == expected["other_leg"]
    tolerance.tight(helper.implied_quote(), expected["implied_quote"])


@pytest.mark.parametrize("case", _cases("error"))
def test_messages(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    with pytest.raises(LibraryException) as error:
        _build(case["inputs"], _curve(0.010, 0.025, 0.040), _curve(0.050, 0.060, 0.070)).implied_quote()
    assert str(error.value) == case["expected"]["message"]


@pytest.mark.parametrize("case", _cases("moving"))
def test_dates_of_a_moving_helper(case: dict[str, Any]) -> None:
    rows = case["expected"]["rows"]
    ObservableSettings().evaluation_date = _TODAY
    flat = FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed())
    helper = _build(case["inputs"], flat, flat)
    differences: list[str] = []
    for row in rows:
        today, *expected = (int(x) for x in row.split())
        ObservableSettings().evaluation_date = Date(today)
        if _dates(helper) != expected:
            differences.append(f"{today}: {_dates(helper)}, C++ {expected}")
    assert len(rows) == 183
    assert not differences, f"{len(differences)} differences, first {differences[0]}"


def test_the_reference_is_complete() -> None:
    kinds = ("dates", "quote", "options", "error", "moving")
    assert sum(len(_cases(kind)) for kind in kinds) == len(_CASES) == 175
