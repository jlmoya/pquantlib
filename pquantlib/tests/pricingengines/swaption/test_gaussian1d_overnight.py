"""The Gaussian engines for swaptions on swaps with an overnight leg, or with payments after the end of a period.

Reference: ``migration-harness/cpp/probes/java/pricingengines/swaption/gaussian1d_overnight_probe.cpp``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import pytest

from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import BermudanExercise, EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.nonstandard_swap import NonstandardSwap
from pquantlib.instruments.nonstandard_swaption import NonstandardSwaption
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.gaussian1d_jamshidian_swaption_engine import (
    Gaussian1dJamshidianSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_nonstandard_swaption_engine import (
    Gaussian1dNonstandardSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import (
    Gaussian1dSwaptionEngine,
    Probabilities,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.rebated_exercise import RebatedExercise
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/pricingengines/swaption/gaussian1d/overnight")["cases"]
}
_FOLLOWING = BusinessDayConvention.Following
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_TODAY = Date.from_ymd(16, Month.September, 2015)


def _zeros(first: float, last: float) -> InterpolatedZeroCurve:
    dates = [_TODAY, _TODAY + Period(2, TimeUnit.Years), _TODAY + Period(10, TimeUnit.Years)]
    return InterpolatedZeroCurve(dates, [first, 0.5 * (first + last), last], Actual365Fixed())


_CURVE = _zeros(0.02, 0.04)
_OTHER = _zeros(0.015, 0.03)
_SOFR = Sofr(_CURVE)
_CALENDAR = _SOFR.fixing_calendar()
_DATES = [Date.from_ymd(d, Month.September, y) for d, y in ((16, 2016), (18, 2017), (18, 2018))]
_BERMUDAN = BermudanExercise(_DATES)
_REBATED = RebatedExercise(_BERMUDAN, [0.01, -0.005, 0.0075], 5, _CALENDAR, _FOLLOWING)
_TYPES = {"payer": SwapType.Payer, "receiver": SwapType.Receiver}


class _Terms(NamedTuple):
    """What is said about the overnight leg."""

    overnight_index: Sofr = _SOFR
    spread: float = 0.0
    lag: int = 0
    lookback: int | None = None
    lockout: int = 0
    shift: bool = False
    telescopic: bool = False
    averaging: RateAveraging = RateAveraging.Compound


_TERMS = {
    "plain": _Terms(),
    "spread": _Terms(spread=0.002),
    "lag": _Terms(lag=2),
    "lookback": _Terms(lookback=5),
    "lookback, shift": _Terms(lookback=5, shift=True),
    "lookback, shift, lockout, lag": _Terms(lag=2, lookback=5, lockout=2, shift=True),
    "telescopic": _Terms(telescopic=True),
    "averaged": _Terms(averaging=RateAveraging.Simple),
    "other curve": _Terms(Sofr(_OTHER), lag=2),
    "no curve": _Terms(Sofr(), lag=2),
}


@pytest.fixture(autouse=True)
def _pin_eval_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _model() -> Gsr:
    return Gsr(_CURVE, [Date.from_ymd(16, Month.September, 2017)], [0.012, 0.009], 0.02, 9.0)


def _schedule(
    months: int, day: int = 20, calendar: Calendar = _CALENDAR, convention: BusinessDayConvention = _MODIFIED
) -> Schedule:
    return Schedule.from_rule(
        Date.from_ymd(day, Month.September, 2016),
        Date.from_ymd(day, Month.September, 2019),
        Period(months, TimeUnit.Months),
        calendar,
        convention,
        convention,
        DateGeneration.Forward,
        False,
    )


def _overnight(name: str, swap_type: SwapType) -> OvernightIndexedSwap:
    terms = _TERMS[name]
    return OvernightIndexedSwap(
        swap_type,
        100.0,
        _schedule(12),
        0.032,
        Actual360(),
        terms.overnight_index,
        terms.spread,
        terms.lag,
        _FOLLOWING,
        _CALENDAR,
        terms.telescopic,
        terms.averaging,
        terms.lookback,
        terms.lockout,
        terms.shift,
        overnight_schedule=_schedule(6),
    )


def _check(option: Swaption | NonstandardSwaption, expected: dict[str, Any]) -> None:
    tolerance.tight(option.npv(), expected["npv"])
    results = option.additional_results()
    assert ("probabilities" in results) == ("probabilities" in expected)
    for actual, e in zip(results.get("probabilities", []), expected.get("probabilities", []), strict=True):
        tolerance.tight(actual, e)


@pytest.mark.parametrize("terms", list(_TERMS))
@pytest.mark.parametrize("swap_type", list(_TYPES))
def test_standard_swaptions(swap_type: str, terms: str) -> None:
    swap = _overnight(terms, _TYPES[swap_type])
    european = Swaption(swap, EuropeanExercise(_DATES[0]))
    european.set_pricing_engine(Gaussian1dSwaptionEngine(_model(), 8, 5.0))
    _check(european, _CASES[f"standard/european/{swap_type}/{terms}"])
    bermudan = Swaption(swap, _BERMUDAN)
    bermudan.set_pricing_engine(
        Gaussian1dSwaptionEngine(_model(), 8, 5.0, True, False, _OTHER, Probabilities.Digital)
    )
    _check(bermudan, _CASES[f"standard/bermudan/{swap_type}/{terms}"])


@pytest.mark.parametrize("terms", list(_TERMS))
@pytest.mark.parametrize("swap_type", list(_TYPES))
def test_swaptions_on_a_converted_swap(swap_type: str, terms: str) -> None:
    option = NonstandardSwaption(
        NonstandardSwap.from_swap(_overnight(terms, _TYPES[swap_type])), _BERMUDAN
    )
    option.set_pricing_engine(Gaussian1dNonstandardSwaptionEngine(_model(), 8, 5.0))
    _check(option, _CASES[f"converted/{swap_type}/{terms}"])


def _stepped(swap_type: SwapType, exchange: bool, lag: int) -> NonstandardSwap:
    return NonstandardSwap(
        swap_type,
        [100.0, 80.0, 60.0],
        [100.0, 100.0, 80.0, 80.0, 60.0, 60.0],
        _schedule(12),
        [0.025, 0.03, 0.035],
        Thirty360(Convention.BondBasis),
        _schedule(6),
        _SOFR,
        [1.0, 1.0, 0.9, 0.9, 1.1, 1.1],
        [0.001] * 6,
        Actual360(),
        exchange,
        exchange,
        _FOLLOWING,
        lag,
        _CALENDAR,
    )


@pytest.mark.parametrize("lag", [0, 2])
@pytest.mark.parametrize("exchange", [False, True])
@pytest.mark.parametrize("swap_type", list(_TYPES))
def test_swaptions_on_a_swap_with_steps(swap_type: str, exchange: bool, lag: int) -> None:
    """Payments of capital come between the coupons, so that these have other positions in the leg."""
    option = NonstandardSwaption(
        _stepped(_TYPES[swap_type], exchange, lag), _REBATED if exchange else _BERMUDAN
    )
    option.set_pricing_engine(
        Gaussian1dNonstandardSwaptionEngine(
            _model(),
            8,
            5.0,
            True,
            True,
            SimpleQuote(0.02) if exchange else None,
            _OTHER if exchange else None,
            Probabilities.Naive,
        )
    )
    _check(option, _CASES[f"stepped/{swap_type}/{'exchanges' if exchange else 'simple'}/{lag}"])


@pytest.mark.parametrize("exchange", [False, True])
@pytest.mark.parametrize("swap_type", list(_TYPES))
def test_what_is_exercised_into(swap_type: str, exchange: bool) -> None:
    """The calibration baskets are fitted to it."""
    option = NonstandardSwaption(_stepped(_TYPES[swap_type], exchange, 2), _BERMUDAN)
    engine = Gaussian1dNonstandardSwaptionEngine(
        _model(),
        8,
        5.0,
        True,
        False,
        SimpleQuote(0.02) if exchange else None,
        _OTHER if exchange else None,
    )
    option.set_pricing_engine(engine)
    option.npv()
    expected = _CASES[f"underlying/{swap_type}/{'exchanges' if exchange else 'simple'}"]
    for (d, y), e in zip([(d, y) for d in _DATES for y in (-1.5, 0.0, 2.0)], expected, strict=True):
        tolerance.tight(engine.underlying_npv(d, y), e, reason=f"{d}, {y}")


# --- the decomposition of Jamshidian ------------------------------------------


def _check_jamshidian(name: str, swap: FixedVsFloatingSwap, expiry: Date) -> None:
    option = Swaption(swap, EuropeanExercise(expiry))
    option.set_pricing_engine(Gaussian1dJamshidianSwaptionEngine(_model()))
    expected = _CASES[f"jamshidian/{name}"]
    if "error" in expected:
        with pytest.raises(LibraryException) as e:
            option.npv()
        assert str(e.value) == expected["error"]
    else:
        tolerance.tight(option.npv(), expected["npv"], reason=name)


@pytest.mark.parametrize("terms", list(_TERMS))
@pytest.mark.parametrize("swap_type", list(_TYPES))
def test_jamshidian(swap_type: str, terms: str) -> None:
    _check_jamshidian(f"{swap_type}/{terms}", _overnight(terms, _TYPES[swap_type]), _DATES[0])


@pytest.mark.parametrize("swap_type", list(_TYPES))
def test_jamshidian_with_a_part_of_the_periods(swap_type: str) -> None:
    for name, expiry in (
        ("on a start", Date.from_ymd(20, Month.September, 2016)),
        ("in the first period", Date.from_ymd(21, Month.September, 2016)),
        ("in the second period", _DATES[2]),
    ):
        _check_jamshidian(f"{swap_type}/{name}", _overnight("lag", _TYPES[swap_type]), expiry)


@pytest.mark.parametrize("lag", [0, 3])
@pytest.mark.parametrize("swap_type", list(_TYPES))
def test_jamshidian_with_a_quarterly_overnight_leg(swap_type: str, lag: int) -> None:
    swap = OvernightIndexedSwap(
        _TYPES[swap_type],
        100.0,
        _schedule(6),
        0.032,
        Actual360(),
        _SOFR,
        0.0,
        lag,
        _FOLLOWING,
        _CALENDAR,
        overnight_schedule=_schedule(3),
    )
    _check_jamshidian(f"{swap_type}/quarterly/{lag}", swap, _DATES[1])


@pytest.mark.parametrize("convention", [BusinessDayConvention.Unadjusted, _FOLLOWING])
@pytest.mark.parametrize("swap_type", list(_TYPES))
def test_jamshidian_with_periods_that_end_on_a_weekend(
    swap_type: str, convention: BusinessDayConvention
) -> None:
    swap = VanillaSwap(
        _TYPES[swap_type],
        100.0,
        _schedule(12, 18, TARGET(), convention),
        0.032,
        Thirty360(Convention.BondBasis),
        _schedule(6, 18, TARGET(), convention),
        Euribor(Period(6, TimeUnit.Months), _CURVE),
        0.0,
        Actual360(),
        _FOLLOWING,
    )
    name = "following" if convention == _FOLLOWING else "unadjusted"
    _check_jamshidian(f"{swap_type}/ibor/{name}", swap, _DATES[0])
