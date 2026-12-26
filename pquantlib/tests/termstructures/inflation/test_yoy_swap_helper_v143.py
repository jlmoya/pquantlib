"""YearOnYearInflationSwapHelper prices a year-on-year swap on the nominal curve, against C++ v1.43.

Its quote is an average of the rates of all coupons, weighted with their discount factors. It is
not the rate of the inflation curve at the last fixing, which it equals only on a flat curve.

Reference: migration-harness/references/v143/ts/yoyswaphelper.json
Probe:     migration-harness/cpp/probes/v143_ts_yoyswaphelper/probe.cpp
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any, cast

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex, inflation_period
from pquantlib.indexes.inflation.uk_rpi import UKRPI, YYUKRPI
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.inflation.inflation_helpers import YearOnYearInflationSwapHelper
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import (
    InterpolatedYoYInflationCurve,
)
from pquantlib.termstructures.inflation.piecewise_yoy_inflation_curve import (
    PiecewiseYoYInflationCurve,
)
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = reference_reader.load("v143/ts/yoyswaphelper")
_TODAY = Date.from_ymd(13, Month.August, 2007)
_FLAT = InterpolationType.Flat
_LINEAR = InterpolationType.Linear


@pytest.fixture(autouse=True)
def _market() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY
    IndexManager().clear_histories()
    january = Date.from_ymd(1, Month.January, 2005)
    months = [january + Period(i, TimeUnit.Months) for i in range(len(_REF["fixing_levels"]))]
    UKRPI().add_fixings(months, _REF["fixing_levels"])
    YYUKRPI().add_fixings(months, _REF["fixing_rates"])
    yield
    IndexManager().clear_histories()
    ObservableSettings().evaluation_date = None


def _ratio() -> YoYInflationIndex:
    return YoYInflationIndex.from_underlying(UKRPI())


def _nominal() -> YieldTermStructureProtocol:
    dates = [Date(d) for d in _REF["nominal_dates"]]
    curve = InterpolatedZeroCurve(dates, _REF["nominal_rates"], Actual365Fixed())
    return cast(YieldTermStructureProtocol, curve)


def _nominal_flat(rate: float) -> Callable[[], YieldTermStructureProtocol]:
    return lambda: cast(
        YieldTermStructureProtocol, FlatForward.from_rate(_TODAY, rate, Actual365Fixed())
    )


def _yoy_curve() -> InterpolatedYoYInflationCurve:
    return InterpolatedYoYInflationCurve(
        reference_date=_TODAY,
        dates=[Date(d) for d in _REF["curve_dates"]],
        rates=_REF["curve_rates"],
        frequency=Frequency.Monthly,
        day_counter=Thirty360(Thirty360Convention.BondBasis),
    )


@dataclass(frozen=True)
class _Setup:
    maturity: Date
    index: Callable[[], YoYInflationIndex] = _ratio
    interpolation: InterpolationType = _FLAT
    nominal: Callable[[], YieldTermStructureProtocol] = _nominal
    start: Date | None = None
    day_counter: DayCounter = Thirty360(Thirty360Convention.BondBasis)  # noqa: RUF009
    pillar: PillarChoice = PillarChoice.LastRelevantDate
    custom_pillar: Date | None = None
    lag: Period = Period(2, TimeUnit.Months)  # noqa: RUF009

    def helper(self, quote: float = 0.03) -> YearOnYearInflationSwapHelper:
        return YearOnYearInflationSwapHelper(
            SimpleQuote(quote),
            self.lag,
            self.maturity,
            UnitedKingdom(),
            BusinessDayConvention.ModifiedFollowing,
            self.day_counter,
            self.index(),
            self.interpolation,
            self.nominal(),
            self.pillar,
            self.custom_pillar,
            start_date=self.start,
        )


def _d(day: int, month: Month, year: int) -> Date:
    return Date.from_ymd(day, month, year)


_5Y = _Setup(_d(13, Month.August, 2012))
_10Y = _Setup(_d(13, Month.August, 2017))
_STUB = _Setup(_d(13, Month.February, 2011))
_LATE = _Setup(_d(25, Month.August, 2012), interpolation=_LINEAR)
_CUSTOM = PillarChoice.CustomDate
_SETUPS = {
    "ratio_1y": _Setup(_d(13, Month.August, 2008)),
    "ratio_5y": _5Y,
    "ratio_9y_saturday": _Setup(_d(13, Month.August, 2016)),
    "ratio_5y_linear": replace(_5Y, interpolation=_LINEAR),
    "quoted_5y": replace(_5Y, index=YYUKRPI),
    "quoted_30y_linear": _Setup(_d(13, Month.August, 2037), YYUKRPI, _LINEAR),
    "nominal_0": replace(_10Y, nominal=_nominal_flat(0.0)),
    "nominal_10": replace(_10Y, nominal=_nominal_flat(0.10)),
    "stub": _STUB,
    "stub_isma": replace(_STUB, day_counter=ActualActual(ActualActualConvention.ISMA)),
    "forward_start": _Setup(_d(13, Month.November, 2012), start=_d(13, Month.November, 2007)),
    "past_start": _Setup(_d(1, Month.September, 2009), start=_d(1, Month.September, 2006)),
    "past_start_quoted_linear": _Setup(
        _d(20, Month.August, 2009), YYUKRPI, _LINEAR, start=_d(20, Month.August, 2006)
    ),
    "as_index": replace(_5Y, interpolation=InterpolationType.AsIndex),
    "linear_late": _LATE,
    "linear_late_start_early": replace(_LATE, start=_TODAY),
    "linear_early_start_late": replace(
        _5Y, interpolation=_LINEAR, start=_d(25, Month.August, 2007)
    ),
    "linear_maturity_pillar": replace(
        _5Y, interpolation=_LINEAR, pillar=PillarChoice.MaturityDate
    ),
    "linear_custom_pillar": replace(
        _5Y, interpolation=_LINEAR, pillar=_CUSTOM, custom_pillar=_d(20, Month.June, 2012)
    ),
    "flat_custom_pillar_ignored": replace(
        _5Y, pillar=_CUSTOM, custom_pillar=_d(20, Month.June, 2002)
    ),
}


def _assert_helper(helper: YearOnYearInflationSwapHelper, want: dict[str, Any]) -> None:
    assert helper.earliest_date() == Date(want["earliest_date"])
    assert helper.latest_date() == Date(want["latest_date"])
    assert helper.latest_relevant_date() == Date(want["latest_relevant_date"])
    assert helper.maturity_date() == Date(want["maturity_date"])
    assert helper.pillar_date() == Date(want["pillar_date"])
    tolerance.tight(helper.implied_quote(), want["implied_quote"])
    swap = helper.swap()
    tolerance.tight(swap.npv(), want["swap_npv"])
    tolerance.tight(swap.leg_bps(0), want["fixed_leg_bps"])
    tolerance.tight(swap.leg_bps(1), want["yoy_leg_bps"])
    tolerance.tight(swap.yoy_leg_npv(), want["yoy_leg_npv"])
    for flow, row in zip(swap.fixed_leg(), want["fixed_leg"], strict=True):
        assert isinstance(flow, Coupon)
        dates = [flow.date(), flow.accrual_start_date(), flow.accrual_end_date()]
        assert dates == [Date(d) for d in row[:3]]
        tolerance.tight(flow.accrual_period(), row[3])
    for flow, row in zip(swap.yoy_leg(), want["yoy_leg"], strict=True):
        assert isinstance(flow, YoYInflationCoupon)
        dates = [flow.date(), flow.accrual_start_date(), flow.accrual_end_date()]
        assert dates == [Date(d) for d in row[:3]]
        tolerance.tight(flow.accrual_period(), row[3])
        assert flow.fixing_date() == Date(row[4])
        tolerance.tight(flow.rate(), row[5])


def test_reference_covers_every_setup() -> None:
    assert list(_REF["helpers"]) == list(_SETUPS)
    assert set(_REF["curves"]) == set(_CURVES)
    assert set(_REF["errors"]) == set(_ERRORS)


@pytest.mark.parametrize("key", _SETUPS)
def test_helper_matches_cpp(key: str) -> None:
    helper = _SETUPS[key].helper()
    curve = _yoy_curve()
    helper.set_term_structure(curve)
    _assert_helper(helper, _REF["helpers"][key])


def test_swap_starts_on_the_evaluation_date_unless_a_start_date_is_given() -> None:
    curve = _yoy_curve()
    relative = _5Y.helper()
    fixed = replace(_5Y, start=_TODAY).helper()
    relative.set_term_structure(curve)
    fixed.set_term_structure(curve)
    for today in (_TODAY, _d(17, Month.September, 2007)):
        ObservableSettings().evaluation_date = today
        want = _REF["evaluation_date"]
        _assert_helper(relative, want[f"relative_{today.serial_number()}"])
        _assert_helper(fixed, want[f"fixed_{today.serial_number()}"])


def _no_curve() -> None:
    _5Y.helper().implied_quote()


def _null_curve() -> None:
    _5Y.helper().set_term_structure(None)  # type: ignore[arg-type]


def _evaluation_date_after_maturity() -> None:
    helper = _5Y.helper()
    ObservableSettings().evaluation_date = _d(14, Month.August, 2012)
    helper.implied_quote()


_ERRORS: dict[str, Callable[[], object]] = {
    "custom_pillar_too_early": replace(
        _5Y, interpolation=_LINEAR, pillar=_CUSTOM, custom_pillar=_d(31, Month.May, 2012)
    ).helper,
    "custom_pillar_too_late": replace(
        _5Y, interpolation=_LINEAR, pillar=_CUSTOM, custom_pillar=_d(2, Month.July, 2012)
    ).helper,
    "lag_too_short": replace(
        _5Y, interpolation=_LINEAR, lag=Period(1, TimeUnit.Months)
    ).helper,
    "lag_short_but_flat": replace(_5Y, lag=Period(1, TimeUnit.Months)).helper,
    "no_curve": _no_curve,
    "null_curve": _null_curve,
    "evaluation_date_after_maturity": _evaluation_date_after_maturity,
}


@pytest.mark.parametrize("key", _ERRORS)
def test_errors_match_cpp(key: str) -> None:
    want = _REF["errors"][key]
    if want is None:
        _ERRORS[key]()
        return
    with pytest.raises(LibraryException) as error:
        _ERRORS[key]()
    # the port prints dates and leg numbers in its own way
    message = str(error.value)
    for part in {
        "custom_pillar_too_early": ("must be later than or equal to the instrument's earliest date",),
        "custom_pillar_too_late": (
            "must be before or equal to the instrument's latest relevant date",
        ),
        "no_curve": ("empty Handle cannot be dereferenced",),
        "evaluation_date_after_maturity": (
            "effective date (",
            ") later than or equal to termination date (",
        ),
    }.get(key, (want,)):
        assert part in want
        assert part in message


_CURVES = {
    "ratio_flat": _5Y,
    "ratio_linear": replace(_5Y, interpolation=_LINEAR),
    "quoted_flat": replace(_5Y, index=YYUKRPI),
    "nominal_0": replace(_5Y, nominal=_nominal_flat(0.0)),
    "nominal_10": replace(_5Y, nominal=_nominal_flat(0.10)),
}


@pytest.mark.parametrize("key", _CURVES)
def test_bootstrapped_curve_matches_cpp(key: str) -> None:
    want = _REF["curves"][key]
    helpers = [
        replace(_CURVES[key], maturity=Date(maturity)).helper(quote)
        for maturity, quote in zip(_REF["maturities"], _REF["quotes"], strict=True)
    ]
    curve = PiecewiseYoYInflationCurve(
        reference_date=_TODAY,
        base_date=inflation_period(_TODAY - Period(1, TimeUnit.Months), Frequency.Monthly)[0],
        base_yoy_rate=_REF["quotes"][0],
        frequency=Frequency.Monthly,
        day_counter=Thirty360(Thirty360Convention.BondBasis),
        instruments=helpers,
    )
    assert curve.dates() == [Date(d) for d in want["dates"]]
    assert curve.max_date() == Date(want["max_date"])
    for got, expected in zip(curve.data(), want["data"], strict=True):
        tolerance.tight(got, expected)
    for d, expected in zip(_REF["read_dates"], want["yoy_rates"], strict=True):
        tolerance.tight(curve.yoy_rate(Date(d)), expected)
    for helper, implied, quote in zip(helpers, want["implied_quotes"], _REF["quotes"], strict=True):
        tolerance.tight(helper.implied_quote(), implied)
        tolerance.custom(helper.implied_quote(), quote, abs_tol=6e-13, rel_tol=0.0, reason="C++ is off by up to 5.5e-13")


def test_index_that_was_passed_in_does_not_learn_the_curve() -> None:
    index = _ratio()
    helper = replace(_5Y, index=lambda: index).helper()
    curve = _yoy_curve()
    helper.set_term_structure(curve)
    assert index.yoy_inflation_term_structure() is None
    clone = helper.swap().yoy_inflation_index()
    assert clone is not index
    assert clone.yoy_inflation_term_structure() is curve


def test_expired_yoy_curve_does_not_block_historical_valuation() -> None:
    helper = _5Y.helper()
    curve = PiecewiseYoYInflationCurve(
        reference_date=_TODAY,
        base_date=inflation_period(_TODAY - Period(1, TimeUnit.Months), Frequency.Monthly)[0],
        base_yoy_rate=0.03,
        frequency=Frequency.Monthly,
        day_counter=Thirty360(Thirty360Convention.BondBasis),
        instruments=[helper],
    )
    helper.set_term_structure(curve)
    expired = weakref.ref(helper)
    del helper, curve
    ObservableSettings().evaluation_date = _d(14, Month.August, 2012)
    assert expired() is None
    ObservableSettings().evaluation_date = _TODAY
    live = _5Y.helper()
    live.set_term_structure(_yoy_curve())
    _assert_helper(live, _REF["evaluation_date"][f"relative_{_TODAY.serial_number()}"])
