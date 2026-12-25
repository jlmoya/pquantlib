"""Zero-coupon swap helpers and both piecewise inflation curves, against C++, while their market changes.

Reference: migration-harness/references/v143/inflation/curves.json
Probe:     migration-harness/cpp/probes/v143_inflation_curves/probe.cpp
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.au_cpi import AUCPI
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP, YYEUHICP
from pquantlib.indexes.inflation.inflation_index import InflationIndex
from pquantlib.math.interpolations.cubic_interpolation import CubicNaturalSpline
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.inflation.inflation_helpers import (
    YearOnYearInflationSwapHelper,
    ZeroCouponInflationSwapHelper,
)
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.inflation.piecewise_yoy_inflation_curve import PiecewiseYoYInflationCurve
from pquantlib.termstructures.inflation.piecewise_zero_inflation_curve import PiecewiseZeroInflationCurve
from pquantlib.termstructures.inflation.seasonality import MultiplicativePriceSeasonality
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.cpp_text import with_iso_dates
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = load("v143/inflation/curves")
_TODAY = Date.from_ymd(4, Month.February, 2026)
_LATER = Date.from_ymd(20, Month.March, 2026)
_START = Date.from_ymd(6, Month.February, 2026)
_NOVEMBER = Date.from_ymd(1, Month.November, 2025)
_DATES = [
    Date.from_ymd(15, Month.November, 2026),
    Date.from_ymd(1, Month.June, 2028),
    Date.from_ymd(1, Month.November, 2030),
]
_BOND = Thirty360(Convention.BondBasis)
_INTERPOLATORS = {"linear": LinearInterpolation, "spline": CubicNaturalSpline}
_FACTORS = [1.003, 1.001, 0.999, 1.002, 1.0, 0.998, 0.997, 1.001, 1.002, 0.999, 1.0, 0.998]


class _Flag:
    up = False

    def update(self) -> None:
        self.up = True

    def lowered(self) -> bool:
        was, self.up = self.up, False
        return was


def _store(index: InflationIndex, first: float, step: float) -> None:
    index.clear_fixings()
    for m in range(0, 24, 12 // int(index.frequency())):
        index.add_fixing(Date.from_ymd(1, Month(m % 12 + 1), 2024 + m // 12), first + step * m)


def _same(call: Callable[[], Any], expected: Any, where: str) -> None:
    if isinstance(expected, dict):
        with pytest.raises(LibraryException) as e:
            call()
        assert str(e.value) == with_iso_dates(str(expected["error"])), where  # pyright: ignore[reportUnknownArgumentType]
    elif isinstance(expected, float):
        tight(call(), expected, reason=where)
    else:
        assert call() == expected, where


def _maybe(serial: int | None) -> Date | None:
    return None if serial is None else Date(serial)


def _helper_id(c: dict[str, Any]) -> str:
    return "-".join(str(c[k]) for k in ("index", "start", "end", "lag", "linear", "pillar"))


@pytest.mark.parametrize("case", _REF["helpers"], ids=_helper_id)
def test_helper(case: dict[str, Any]) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    index = EUHICP() if case["index"] == "HICP" else AUCPI(Frequency.Quarterly, False)
    _store(index, 120.0, 0.25)
    pillar = {"last": PillarChoice.LastRelevantDate, "maturity": PillarChoice.MaturityDate}.get(
        case["pillar"], PillarChoice.CustomDate
    )

    def build() -> ZeroCouponInflationSwapHelper:
        return ZeroCouponInflationSwapHelper(
            0.02, Period(case["lag"], TimeUnit.Months), Date(case["end"]), TARGET(),
            BusinessDayConvention.ModifiedFollowing, _BOND, index,
            InterpolationType.Linear if case["linear"] else InterpolationType.Flat,
            pillar, _maybe(case["custom"]), start_date=_maybe(case["start"]),
        )

    expected = case["helper"]
    if "dates" not in expected:
        _same(build, expected, "constructor")
        return
    helper = build()
    dates = (
        helper.earliest_date(), helper.latest_date(), helper.pillar_date(), helper.maturity_date(),
        helper.latest_relevant_date(),
    )
    assert [d.serial for d in dates] == expected["dates"]
    assert helper.swap().start_date().serial == expected["swap_start"]
    _same(helper.implied_quote, expected["without_curve"], "without_curve")

    curve = InterpolatedZeroInflationCurve(
        _TODAY,
        [Date.from_ymd(1, Month.October, 2025), Date.from_ymd(1, Month.January, 2029),
         Date.from_ymd(1, Month.January, 2034)],
        [0.019, 0.022, 0.026], index.frequency(), Actual365Fixed(),
    )
    helper.set_term_structure(curve)
    _same(helper.implied_quote, expected["implied"], "implied")
    _same(helper.quote_error, expected["error"], "error")
    flag = _Flag()
    helper.register_with(flag)
    index.add_fixing(Date.from_ymd(1, Month.October, 2025), 126.5, True)
    assert flag.lowered() == expected["fixing_notified"]
    _same(helper.implied_quote, expected["after_fixing"], "after_fixing")
    settings.evaluation_date = _LATER
    assert flag.lowered() == expected["date_notified"]
    assert helper.swap().start_date().serial == expected["later_start"]
    assert helper.pillar_date().serial == expected["later_pillar"]
    _same(helper.implied_quote, expected["later_implied"], "later_implied")
    assert (index.zero_inflation_term_structure() is None) == expected["index_untouched"]


def _follow(
    curve: PiecewiseZeroInflationCurve | PiecewiseYoYInflationCurve,
    rate: Callable[[Date], float],
    steps: list[dict[str, Any]],
    changes: dict[str, Callable[[], object]],
) -> None:
    flag = _Flag()
    curve.register_with(flag)
    for step in steps:
        where = step["step"]
        changes[where]()
        assert flag.lowered() == step["notified"], where
        if "error" in step:
            _same(curve.dates, {"error": step["error"]}, where)
            continue
        assert [d.serial for d in curve.dates()] == step["dates"], where
        assert curve.nodes() == list(zip(curve.dates(), curve.data(), strict=True))
        assert curve.max_date().serial == step["max_date"], where
        assert curve.base_date().serial == step["base_date"], where
        found = {"data": curve.data(), "times": curve.times(), "rates": [rate(d) for d in _DATES]}
        for name, values in found.items():
            for i, (a, x) in enumerate(zip(values, step[name], strict=True)):
                tight(a, x, reason=f"{where} {name} {i}")


def _curve_id(c: dict[str, Any]) -> str:
    flags = ("started", "linear", "follows_fixings")
    return "-".join([c["name"], *(f for f in flags if c.get(f))])


@pytest.mark.parametrize("case", _REF["zero_curves"], ids=_curve_id)
def test_zero_curve_follows_its_market(case: dict[str, Any]) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    index = EUHICP()
    _store(index, 120.0, 0.25)
    quotes = [SimpleQuote(x) for x in (0.0205, 0.0215, 0.0225, 0.0235)]
    helpers = [
        ZeroCouponInflationSwapHelper(
            quote, Period(3, TimeUnit.Months), _START + Period(years, TimeUnit.Years), TARGET(),
            BusinessDayConvention.ModifiedFollowing, _BOND, index,
            InterpolationType.Linear if case["linear"] else InterpolationType.Flat,
            start_date=_START if case["started"] else None,
        )
        for quote, years in zip(quotes, (1, 2, 5, 10), strict=True)
    ]
    curve = PiecewiseZeroInflationCurve(
        _TODAY, index.last_fixing_date if case["follows_fixings"] else _NOVEMBER, Frequency.Monthly,
        Actual365Fixed(), helpers, interpolator=_INTERPOLATORS[case["name"]],
    )
    seasonality = MultiplicativePriceSeasonality(Date.from_ymd(1, Month.January, 2024), Frequency.Monthly, _FACTORS)
    changes: dict[str, Callable[[], object]] = {
        "built": lambda: None,
        "quote": lambda: quotes[1].set_value(0.0221),
        "fixing": lambda: index.add_fixing(_NOVEMBER, 125.9, True),
        "new fixing": lambda: index.add_fixing(Date.from_ymd(1, Month.January, 2026), 126.25),
        "bad quote": lambda: quotes[2].set_value(-1.5),
        "good quote": lambda: quotes[2].set_value(0.0229),
        "seasonality": lambda: curve.set_seasonality(seasonality),
        "no seasonality": lambda: curve.set_seasonality(None),
        "date": lambda: setattr(settings, "evaluation_date", _LATER),
        "quote later": lambda: quotes[0].set_value(0.0199),
        "no quote": quotes[3].reset,
    }
    _follow(curve, curve.zero_rate, case["steps"], changes)


@pytest.mark.parametrize("case", _REF["yoy_curves"], ids=_curve_id)
def test_yoy_curve_follows_its_market(case: dict[str, Any]) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    index = YYEUHICP()
    _store(index, 0.019, 0.0001)
    quotes = [SimpleQuote(x) for x in (0.0205, 0.0215, 0.0225, 0.0235)]
    rate = SimpleQuote(0.03)
    nominal = FlatForward(None, rate, Actual365Fixed(), settlement_days=0, calendar=NullCalendar())
    helpers = [
        YearOnYearInflationSwapHelper(
            quote, Period(3, TimeUnit.Months), _START + Period(years, TimeUnit.Years), TARGET(),
            BusinessDayConvention.ModifiedFollowing, _BOND, index,
            InterpolationType.Linear if case["linear"] else InterpolationType.Flat, nominal,
            start_date=_START if case["started"] else None,
        )
        for quote, years in zip(quotes, (1, 2, 5, 10), strict=True)
    ]
    curve = PiecewiseYoYInflationCurve(
        _TODAY, _NOVEMBER, 0.0197, Frequency.Monthly, Actual365Fixed(), helpers,
        interpolator=_INTERPOLATORS[case["name"]],
    )
    changes: dict[str, Callable[[], object]] = {
        "built": lambda: None,
        "quote": lambda: quotes[1].set_value(0.0221),
        "nominal": lambda: rate.set_value(0.05),
        "fixing": lambda: index.add_fixing(Date.from_ymd(1, Month.December, 2025), 0.0216, True),
        "bad quote": lambda: quotes[2].set_value(-1.5),
        "good quote": lambda: quotes[2].set_value(0.0229),
        "date": lambda: setattr(settings, "evaluation_date", _LATER),
        "quote later": lambda: quotes[0].set_value(0.0199),
        "no quote": quotes[3].reset,
    }
    _follow(curve, curve.yoy_rate, case["steps"], changes)


def test_curves_without_helpers() -> None:
    with pytest.raises(LibraryException, match=_REF["empty"]["zero"]["error"]):
        PiecewiseZeroInflationCurve(_TODAY, _NOVEMBER, Frequency.Monthly, Actual365Fixed(), [])
    with pytest.raises(LibraryException, match=_REF["empty"]["yoy"]["error"]):
        PiecewiseYoYInflationCurve(_TODAY, _NOVEMBER, 0.02, Frequency.Monthly, Actual365Fixed(), [])
