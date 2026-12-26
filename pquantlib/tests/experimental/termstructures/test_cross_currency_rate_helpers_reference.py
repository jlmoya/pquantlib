"""Dates, implied quotes, bootstrapped curves and refused inputs of the three cross-currency rate helpers.

C++ probe: migration-harness/cpp/probes/java/experimental/termstructures/cross_currency_rate_helpers_probe.cpp.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.termstructures.cross_currency_rate_helpers import (
    ConstNotionalCrossCurrencyBasisSwapRateHelper,
    ConstNotionalCrossCurrencySwapRateHelper,
    CrossCurrencySwapRateHelperBase,
    MtMCrossCurrencyBasisSwapRateHelper,
)
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.math.interpolations.log_interpolation import LogLinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.termstructures.yield_.zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/experimental/termstructures/cross/currency/rate/helpers")["cases"]
_TODAY = Date.from_ymd(28, Month.January, 2026)
_CALENDAR = UnitedStates(UnitedStates.Market.GovernmentBond)


def _cases(kind: str) -> list[Any]:
    return [pytest.param(c, id=c["name"]) for c in _CASES if c["name"].startswith(kind + "/")]


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _curve(r1: float, r2: float, r3: float) -> InterpolatedZeroCurve:
    dates = [_TODAY, _TODAY + Period(3, TimeUnit.Years), _TODAY + Period(40, TimeUnit.Years)]
    return InterpolatedZeroCurve(dates, [r1, r2, r3], Actual365Fixed())


class _Market:
    def __init__(self) -> None:
        self.base_forecast = _curve(0.010, 0.025, 0.040)
        self.quote_forecast = _curve(0.030, 0.035, 0.045)
        self.collateral = _curve(0.028, 0.033, 0.042)
        self.solved = _curve(0.012, 0.030, 0.043)


def _frequency(text: str) -> Frequency | None:
    return None if text == "unset" else Frequency(int(text))


def _make(
    inputs: dict[str, Any],
    base_forecast: YieldTermStructureProtocol,
    quote_forecast: YieldTermStructureProtocol,
    collateral: YieldTermStructureProtocol | None,
    *,
    quote: float = 0.0,
    months: int | None = None,
) -> CrossCurrencySwapRateHelperBase:
    kind, overnight, lag = inputs["kind"], inputs["overnight"], inputs["lag"]
    collateral_on_base = inputs["collateral_on_base"]
    base = Eonia(base_forecast) if overnight else Euribor(_months(3), base_forecast)
    q = SimpleQuote(quote)
    tenor = _months(inputs["months"] if months is None else months)
    end_of_month = inputs["end_of_month"]
    if kind == "fixed_float":
        return ConstNotionalCrossCurrencySwapRateHelper(
            q,
            tenor,
            2,
            _CALENDAR,
            BusinessDayConvention.Following,
            end_of_month,
            Frequency.Semiannual,
            Thirty360(Convention.BondBasis),
            base,
            collateral,
            collateral_on_base,
            lag,
            float_payment_frequency=_frequency(inputs["frequency"]),
        )
    terms = (
        q,
        tenor,
        2,
        _CALENDAR,
        BusinessDayConvention.ModifiedFollowing,
        end_of_month,
        base,
        Sofr(quote_forecast) if overnight else USDLibor(_months(3), quote_forecast),
        collateral,
        collateral_on_base,
        inputs["basis_on_base"],
    )
    payments = (_frequency(inputs["frequency"]), lag, _frequency(inputs["quote_frequency"]))
    if kind == "const_basis":
        return ConstNotionalCrossCurrencyBasisSwapRateHelper(*terms, *payments)
    return MtMCrossCurrencyBasisSwapRateHelper(*terms, inputs["base_resettable"], *payments)


def _set_coupons(inputs: dict[str, Any]) -> None:
    if inputs["par"]:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()


def _dates(h: CrossCurrencySwapRateHelperBase) -> list[int]:
    dates = [h.earliest_date(), h.maturity_date(), h.latest_relevant_date(), h.pillar_date(), h.latest_date()]
    return [d.serial_number() for d in dates]


@pytest.mark.parametrize("case", _cases("dates"))
def test_dates(case: dict[str, Any]) -> None:
    differences: list[str] = []
    moving: CrossCurrencySwapRateHelperBase | None = None
    for row in case["expected"]["rows"]:
        today, *expected = (int(x) for x in row.split())
        ObservableSettings().evaluation_date = Date(today)
        flat = FlatForward.from_rate(Date(today), 0.02, Actual365Fixed())
        actual = _dates(_make(case["inputs"], flat, flat, flat))
        if moving is None:
            moving = _make(case["inputs"], flat, flat, flat)
        # the first helper follows the evaluation date
        if actual != expected or _dates(moving) != expected:
            differences.append(f"{today}: new {actual}, moved {_dates(moving)}, C++ {expected}")
    assert len(case["expected"]["rows"]) == 67
    assert not differences, f"{len(differences)} differences, first {differences[0]}"


@pytest.mark.parametrize("case", _cases("quote"))
def test_implied_quote(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    _set_coupons(case["inputs"])
    market = _Market()
    helper = _make(case["inputs"], market.base_forecast, market.quote_forecast, market.collateral)
    helper.set_term_structure(market.solved)
    tolerance.tight(helper.implied_quote(), case["expected"]["implied_quote"])


@pytest.mark.parametrize("case", _cases("curve"))
def test_bootstrapped_curve(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    inputs = case["inputs"]
    _set_coupons(inputs)
    market = _Market()
    first, step = (0.025, 0.002) if inputs["kind"] == "fixed_float" else (-0.00145, -0.0003)
    helpers: list[CrossCurrencySwapRateHelperBase] = []
    quote = first
    for months in (12, 24, 60, 120, 240):
        helpers.append(
            _make(
                inputs, market.base_forecast, market.quote_forecast, market.collateral, quote=quote, months=months
            )
        )
        quote += step
    curve = PiecewiseYieldCurve(
        Discount, _TODAY, helpers, Actual365Fixed(), interpolator=LogLinearInterpolation
    )
    for helper, point in zip(helpers, case["expected"]["points"], strict=True):
        assert helper.pillar_date().serial_number() == point["date"]
        tolerance.tight(curve.discount(helper.pillar_date()), point["discount"])
        tolerance.tight(curve.discount(helper.maturity_date()), point["maturity_discount"])


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


@pytest.mark.parametrize("case", _cases("observed"))
def test_observed(case: dict[str, Any]) -> None:
    """A curve cannot be exchanged here, so C++'s relinked handle is a second helper."""
    ObservableSettings().evaluation_date = _TODAY
    expected = case["expected"]
    market = _Market()
    helpers = [
        _make(case["inputs"], market.base_forecast, market.quote_forecast, collateral)
        for collateral in (None, market.collateral, market.base_forecast)
    ]
    for helper, quote in zip(helpers[1:], ("first_quote", "second_quote"), strict=True):
        helper.set_term_structure(market.solved)
        tolerance.tight(helper.implied_quote(), expected[quote])

    flag = _Flag()
    helpers[1].register_with(flag)
    market.collateral.notify_observers()
    assert flag.up is expected["notified_when_linked"] is expected["notified_when_relinked"]

    before = [int(x) for x in expected["dates"].split()]
    after = [int(x) for x in expected["dates_40_days_later"].split()]
    assert [_dates(h) for h in helpers] == [before] * 3
    ObservableSettings().evaluation_date = _TODAY + 40
    assert [_dates(h) for h in helpers] == [after] * 3


@pytest.mark.parametrize("case", _cases("error"))
def test_refused(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    expected = case["expected"]
    market = _Market()

    def quote() -> None:
        helper = _make(
            case["inputs"],
            market.base_forecast,
            market.quote_forecast,
            market.collateral if expected["with_collateral"] else None,
        )
        if expected["with_curve"]:
            helper.set_term_structure(market.solved)
        helper.implied_quote()

    with pytest.raises(LibraryException) as e:
        quote()
    assert str(e.value) == expected["message"]


def test_the_reference_is_complete() -> None:
    kinds = ("dates", "quote", "curve", "observed", "error")
    assert [len(_cases(kind)) for kind in kinds] == [15, 82, 5, 3, 14]
    assert len(_CASES) == 119
