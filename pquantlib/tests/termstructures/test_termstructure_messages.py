"""What curves, futures helpers and volatility surfaces refuse and take, against C++."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor3M
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.zabr_formula import ZabrEvaluation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.interpolated_default_density_curve import InterpolatedDefaultDensityCurve
from pquantlib.termstructures.credit.interpolated_hazard_rate_curve import InterpolatedHazardRateCurve
from pquantlib.termstructures.credit.interpolated_survival_probability_curve import (
    InterpolatedSurvivalProbabilityCurve,
)
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.termstructures.volatility.equity_fx.piecewise_black_variance_surface import (
    PiecewiseBlackVarianceSurface,
)
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.volatility.swaption.zabr_swaption_volatility_cube import (
    ZabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.zabr import ZabrModel
from pquantlib.termstructures.volatility.zabr_smile_section import ZabrSmileSection
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.futures_rate_helper import FuturesRateHelper, FuturesType
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.termstructures.yield_.interpolated_forward_curve import InterpolatedForwardCurve
from pquantlib.termstructures.yield_.interpolated_simple_zero_curve import InterpolatedSimpleZeroCurve
from pquantlib.termstructures.yield_.interpolated_spread_discount_curve import InterpolatedSpreadDiscountCurve
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"]
    for c in reference_reader.load("java/termstructures/termstructure/messages")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_A, _B = _TODAY + 100, _TODAY + 200
_DC = Actual365Fixed()
_THIRTY = Thirty360(Convention.European)
_FOLLOWING = BusinessDayConvention.Following


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = saved


def _check_message(name: str, action: Callable[[], Any]) -> None:
    text = _CASES["refused: " + name]["message"]
    if text == "none":
        action()
    else:
        with pytest.raises(LibraryException, match=re.escape(text) + "$"):
            action()


def _spread(dates: Sequence[Date], data: Sequence[float], dc: DayCounter) -> Any:
    return InterpolatedSpreadDiscountCurve(FlatForward.from_rate(_TODAY, 0.02, dc), dates, data)


_CURVES: dict[str, Callable[[Sequence[Date], Sequence[float], DayCounter], Any]] = {
    "discount": InterpolatedDiscountCurve,
    "zero": InterpolatedZeroCurve,
    "simple zero": InterpolatedSimpleZeroCurve,
    "forward": InterpolatedForwardCurve,
    "linear forward": lambda d, x, c: InterpolatedForwardCurve(d, x, c, interpolator=LinearInterpolation),
    "spread discount": _spread,
    "survival": InterpolatedSurvivalProbabilityCurve,
    "hazard": InterpolatedHazardRateCurve,
    "density": InterpolatedDefaultDensityCurve,
    "zero inflation": lambda d, x, c: InterpolatedZeroInflationCurve(_TODAY, d, x, Frequency.Monthly, c),
    "year-on-year inflation": lambda d, x, c: InterpolatedYoYInflationCurve(_TODAY, d, x, Frequency.Monthly, c),
}
_THIRTIETH = Date.from_ymd(30, Month.January, 2016)
_NODES: dict[str, tuple[list[Date], list[float], DayCounter]] = {
    "good": ([_TODAY, _A, _B], [1.0, 0.9, 0.8], _DC),
    "one date": ([_TODAY], [1.0], _DC),
    "less data": ([_TODAY, _A, _B], [1.0, 0.9], _DC),
    "first below one": ([_TODAY, _A, _B], [0.99, 0.9, 0.8], _DC),
    "rising": ([_TODAY, _A, _B], [1.0, 0.9, 0.95], _DC),
    "zero": ([_TODAY, _A, _B], [1.0, 0.0, 0.95], _DC),
    "negative": ([_TODAY, _A, _B], [1.0, -0.1, 0.95], _DC),
    "minus two": ([_TODAY, _A, _B], [1.0, -2.0, 0.95], _DC),
    "not sorted": ([_TODAY, _B, _A], [1.0, 0.9, 0.8], _DC),
    "not sorted and negative": ([_TODAY, _B, _A], [1.0, -2.0, 0.8], _DC),
    "twice the same date": ([_TODAY, _A, _A], [1.0, 0.9, 0.8], _DC),
    "twice the same time": ([_TODAY, _THIRTIETH, _THIRTIETH + 1], [1.0, 0.9, 0.8], _THIRTY),
    "first date in the past": ([_TODAY - 30, _A, _B], [1.0, 0.9, 0.8], _DC),
}


@pytest.mark.parametrize("nodes", _NODES)
@pytest.mark.parametrize("curve", _CURVES)
def test_curve_refusals(curve: str, nodes: str) -> None:
    _check_message(f"{curve}, {nodes}", lambda: _CURVES[curve](*_NODES[nodes]))


@pytest.mark.parametrize("make", list(_CURVES.values()), ids=list(_CURVES))
def test_curve_without_dates(make: Callable[..., Any]) -> None:
    with pytest.raises(LibraryException):
        make([], [], _DC)


def test_forward_curve_of_one_date() -> None:
    curve = InterpolatedForwardCurve([_TODAY], [0.03], _DC)
    actual = [curve.discount(0.0), curve.discount(1.0, True), curve.discount(3.0, True)]
    for value, expected in zip(actual, _CASES["forward curve of one date"]["discounts"], strict=True):
        tolerance.tight(value, expected)


_FUTURES = [name for name in _CASES if name.startswith("futures: ")]


@pytest.mark.parametrize("name", _FUTURES)
def test_futures(name: str) -> None:
    contract, end = name.removeprefix("futures: ").split(", ")
    kind = FuturesType[contract.split()[0]]
    start = Date.from_ymd(16 if "an IMM date" in contract else 11, Month.December, 2015)
    curve = FlatForward.from_rate(_TODAY, 0.02, _DC)
    dates = {"no end": None, "end": start + 80, "end before": start - 10, "end at the start": start}

    def make() -> FuturesRateHelper:
        if end == "months":
            return FuturesRateHelper(
                98.0,
                start,
                length_in_months=3,
                calendar=TARGET(),
                convention=BusinessDayConvention.ModifiedFollowing,
                end_of_month=False,
                day_counter=_DC,
                futures_type=kind,
            )
        if end == "index":
            return FuturesRateHelper(
                98.0, start, ibor_index=Euribor3M(curve), convexity_adjustment=0.001, futures_type=kind
            )
        return FuturesRateHelper(
            98.0, start, ibor_end_date=dates[end], day_counter=_DC, convexity_adjustment=0.001, futures_type=kind
        )

    expected = _CASES[name]
    if "maturity" not in expected:
        with pytest.raises(LibraryException, match=re.escape(expected["message"]) + "$"):
            make()
        return
    helper = make()
    helper.set_term_structure(curve)
    assert helper.maturity_date().serial_number() == expected["maturity"]
    if "message" in expected:
        with pytest.raises(LibraryException, match=re.escape(expected["message"]) + "$"):
            helper.implied_quote()
    elif expected["quote"] is None:
        assert not math.isfinite(helper.implied_quote())
    else:
        tolerance.tight(helper.implied_quote(), expected["quote"])


_TENORS = [Period(1, TimeUnit.Years), Period(2, TimeUnit.Years), Period(3, TimeUnit.Years)]
_STRIKES = [0.01, 0.02, 0.03]


def _cap_surface(tenors: list[Period], strikes: list[float], columns: list[int]) -> Any:
    return CapFloorTermVolSurface(
        business_day_convention=_FOLLOWING,
        option_tenors=tenors,
        strikes=strikes,
        volatilities=[[SimpleQuote(0.2) for _ in range(n)] for n in columns],
        calendar=TARGET(),
        day_counter=_DC,
        reference_date=_TODAY,
    )


@pytest.mark.parametrize(
    ("name", "tenors", "strikes", "columns"),
    [
        ("good", _TENORS, _STRIKES, [3, 3, 3]),
        ("no tenors", [], _STRIKES, [3]),
        ("two rows", _TENORS, _STRIKES, [3, 3]),
        ("first tenor negative", [Period(-1, TimeUnit.Years), *_TENORS[1:]], _STRIKES, [3, 3, 3]),
        ("tenors not rising", [_TENORS[0], _TENORS[2], _TENORS[1]], _STRIKES, [3, 3, 3]),
        ("short first row", _TENORS, _STRIKES, [2, 3, 3]),
        ("short second row", _TENORS, _STRIKES, [3, 2, 3]),
        ("long third row", _TENORS, _STRIKES, [3, 3, 4]),
        ("strikes not rising and short second row", _TENORS, [0.01, 0.03, 0.02], [3, 2, 3]),
        ("short row of numbers", _TENORS, _STRIKES, [2, 2, 2]),
    ],
)
def test_cap_surface(name: str, tenors: list[Period], strikes: list[float], columns: list[int]) -> None:
    _check_message("cap surface, " + name, lambda: _cap_surface(tenors, strikes, columns))


def _smile(date: Date) -> FlatSmileSection:
    return FlatSmileSection(
        exercise_date=date, volatility=0.2, day_counter=_DC, reference_date=_TODAY, atm_level=0.02
    )


@pytest.mark.parametrize(
    ("name", "dates", "smiles"),
    [
        ("no dates", [], []),
        ("one smile", [_A, _B], [_A]),
        ("first date is today", [_TODAY, _B], [_A, _B]),
        ("not sorted", [_B, _A], [_B, _A]),
        ("null smile", [_A, _B], [_A, None]),
    ],
)
def test_piecewise_surface(name: str, dates: list[Date], smiles: list[Date | None]) -> None:
    sections = [None if d is None else _smile(d) for d in smiles]
    _check_message(
        "piecewise surface, " + name,
        lambda: PiecewiseBlackVarianceSurface(
            reference_date=_TODAY, dates=dates, smile_sections=sections, day_counter=_DC
        ),
    )


_VOLS = np.array([[0.2 + 0.03 * i * i - 0.01 * j for j in range(2)] for i in range(3)], dtype=np.float64)


def _grid(dates: list[Date], strikes: Sequence[float] = (90.0, 100.0, 110.0)) -> PiecewiseBlackVarianceSurface:
    return PiecewiseBlackVarianceSurface.make_from_grid(
        reference_date=_TODAY,
        dates=dates,
        strikes=strikes,
        black_vols=_VOLS if dates else np.zeros((3, 0), dtype=np.float64),
        day_counter=_DC,
    )


def test_grid() -> None:
    expected = _CASES["grid"]
    surface = _grid([_A, _B])
    variances = iter(expected["variances"])
    for t in (0.1, 100 / 365.0, 0.4, 200 / 365.0, 0.9):
        for strike in (90.0, 97.0, 110.0):
            tolerance.tight(surface.black_variance_at_time(t, strike, True), next(variances))
    smile = surface.smile_section(_A, True)
    actual = (smile.volatility(95.0), smile.min_strike(), smile.max_strike(), smile.exercise_time())
    for value, reference in zip(actual, expected["smile"], strict=True):
        tolerance.tight(value, reference)
    assert surface.max_date().serial_number() == expected["max_date"]
    _check_message("grid, strike outside", lambda: surface.black_variance_at_time(0.4, 120.0))


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("strikes", lambda: _grid([_A, _B], (90.0, 100.0))),
        ("dates", lambda: _grid([_A, _B, _B + 1])),
        ("date in the past", lambda: _grid([_TODAY - 1, _B])),
        ("not sorted", lambda: _grid([_B, _A])),
        ("no dates", lambda: _grid([])),
    ],
)
def test_grid_refusals(name: str, make: Callable[[], Any]) -> None:
    _check_message("grid, " + name, make)


@pytest.mark.parametrize(
    ("name", "flags"),
    [
        ("three", (False, True, False)),
        ("five", (True, True, True, True, True)),
        ("six", (True, True, True, True, True, False)),
    ],
)
def test_zabr_cube_flags(name: str, flags: tuple[bool, ...]) -> None:
    flat = FlatForward.from_rate(_TODAY, 0.02, _DC)
    two = [Period(1, TimeUnit.Years), Period(5, TimeUnit.Years)]
    cube = ZabrSwaptionVolatilityCube(
        atm_vol_structure=ConstantSwaptionVolatility(
            business_day_convention=_FOLLOWING,
            volatility=0.2,
            reference_date=_TODAY,
            calendar=TARGET(),
            day_counter=_DC,
        ),
        option_tenors=two,
        swap_tenors=two,
        strike_spreads=[-0.01, -0.005, 0.0, 0.005, 0.01],
        vol_spreads=[[SimpleQuote(x) for x in (0.03, 0.01, 0.0, 0.005, 0.02)] for _ in range(4)],
        swap_index_base=EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), flat),
        short_swap_index_base=EuriborSwapIsdaFixA(Period(1, TimeUnit.Years), flat),
        zabr_initial_guess=[[(0.05, 0.7, 0.4, -0.1, 1.0)] * 2] * 2,
        is_parameter_fixed=flags,
    )
    _check_message(f"ZABR cube with {name} flags", lambda: cube.volatility(1.0, 1.0, 0.02))


_ZABR: dict[str, tuple[float, float, tuple[float, ...]]] = {
    "good": (2.0, 0.03, (0.04, 0.5, 0.4, -0.1, 0.75)),
    "beta of one": (2.0, 0.03, (0.2, 1.0, 0.4, -0.1, 0.75)),
    "beta and gamma of one": (2.0, 0.03, (0.2, 1.0, 0.4, -0.1, 1.0)),
    "forward of zero": (2.0, 0.0, (0.04, 0.5, 0.4, -0.1, 1.0)),
    "negative forward": (2.0, -0.01, (0.04, 0.5, 0.4, -0.1, 0.75)),
    "negative gamma": (2.0, 0.03, (0.04, 0.5, 0.4, -0.1, -1.0)),
    "no time": (0.0, 0.03, (0.04, 0.5, 0.4, -0.1, 0.75)),
    "beta above one": (2.0, 0.03, (0.04, 1.5, 0.4, -0.1, 0.75)),
}


@pytest.mark.parametrize("name", _ZABR)
def test_zabr_smile(name: str) -> None:
    time, forward, parameters = _ZABR[name]
    expected = _CASES["ZABR smile, " + name]

    def smile(evaluation: ZabrEvaluation) -> ZabrSmileSection:
        return ZabrSmileSection(
            exercise_time=time, forward=forward, zabr_params=parameters, day_counter=_DC, evaluation=evaluation
        )

    if "message" in expected:
        with pytest.raises(LibraryException, match=re.escape(expected["message"]) + "$"):
            smile(ZabrEvaluation.ShortMaturityLognormal)
        return
    lognormal, normal = smile(ZabrEvaluation.ShortMaturityLognormal), smile(ZabrEvaluation.ShortMaturityNormal)
    alpha, beta, nu, rho, gamma = parameters
    model = ZabrModel(time, forward, alpha, beta, nu, rho, gamma)
    values: dict[str, Callable[[float], float]] = {
        "lognormal": lognormal.volatility,
        "normal": normal.volatility,
        "lognormal price": lognormal.option_price,
        "normal price": normal.option_price,
        "local": model.local_volatility,
    }
    for what, function in values.items():
        for strike, reference in zip((0.0, 0.01, 0.03, 0.05), expected[what], strict=True):
            if isinstance(reference, str):
                with pytest.raises(LibraryException, match=re.escape(reference) + "$"):
                    function(strike)
            elif reference is None:
                assert not math.isfinite(function(strike))
            else:
                tolerance.tight(function(strike), reference)
    assert lognormal.max_strike() == expected["max_strike"]


def test_local_zabr_smile_with_three_parameters() -> None:
    _check_message(
        "local ZABR smile with three parameters",
        lambda: ZabrSmileSection(
            exercise_time=2.0,
            forward=0.03,
            zabr_params=(0.04, 0.5, 0.4),
            evaluation=ZabrEvaluation.LocalVolatility,
        ),
    )
