"""Swaption volatilities that follow their quotes and the evaluation date, and what they refuse.

Reference: ``migration-harness/cpp/probes/java/termstructures/volatility/swaption_vol_market_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.swaption.interpolated_swaption_volatility_cube import (
    InterpolatedSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/termstructures/volatility/swaption/vol/market")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_LATER = Date.from_ymd(4, Month.January, 2016)
_DC = Actual365Fixed()
_OPTIONS = [Period(n, TimeUnit.Years) for n in (1, 3, 5)]
_SWAPS = [Period(n, TimeUnit.Years) for n in (1, 5, 10)]
_SHIFTS = [[0.01, 0.02, 0.04]] * 3


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    before = ObservableSettings().evaluation_date
    ObservableSettings().evaluation_date = _TODAY
    yield
    ObservableSettings().evaluation_date = before


def _quotes(rows: int, columns: int, level: float, step: float) -> list[list[SimpleQuote]]:
    return [[SimpleQuote(level + step * i * i - 0.01 * j) for j in range(columns)] for i in range(rows)]


def _numbers(rows: int, columns: int, level: float) -> list[list[float]]:
    return [[level + 0.01 * i * i - 0.004 * j for j in range(columns)] for i in range(rows)]


def _matrix(
    volatilities: Sequence[Sequence[float | SimpleQuote]],
    *,
    moving: bool = True,
    flat: bool = False,
    volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
    shifts: Sequence[Sequence[float]] | None = None,
    option_tenors: Sequence[Period] | None = None,
    option_dates: Sequence[Date] | None = None,
    swap_tenors: Sequence[Period] = _SWAPS,
) -> SwaptionVolatilityMatrix:
    if option_dates is None and option_tenors is None:
        option_tenors = _OPTIONS
    return SwaptionVolatilityMatrix(
        reference_date=None if moving else _TODAY,
        settlement_days=0 if moving else None,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        option_tenors=option_tenors,
        option_dates=option_dates,
        swap_tenors=swap_tenors,
        volatilities=volatilities,
        day_counter=_DC,
        flat_extrapolation=flat,
        volatility_type=volatility_type,
        shifts=shifts,
    )


def _close(actual: Sequence[float], expected: Sequence[float]) -> None:
    for a, e in zip(actual, expected, strict=True):
        tolerance.tight(a, e)


def _look(name: str, vol: SwaptionVolatilityStructure) -> None:
    expected = _CASES[f"look: {name}"]
    assert vol.max_date().serial_number() == expected["max_date"]
    vols = iter(expected["vols"])
    for t in (0.7, 1.4, 4.2, 6.0):
        for length in (0.5, 3.0, 12.0):
            _close((vol.volatility(t, length, 0.03, True), vol.shift(t, length, True)), next(vols))


def _date_from_time(vol: SwaptionVolatilityMatrix, t: float) -> int | str:
    try:
        return vol.option_date_from_time(t).serial_number()
    except LibraryException as e:
        return str(e)


def _check(name: str, vol: SwaptionVolatilityMatrix) -> None:
    _look(name, vol)
    expected = _CASES[f"matrix: {name}"]
    assert [d.serial_number() for d in vol.option_dates()] == expected["dates"]
    _close(vol.option_times(), expected["times"])
    assert [_date_from_time(vol, t) for t in (0.0, 0.9, 1.7, 4.99, 7.0)] == expected["date from time"]
    years = Period(4, TimeUnit.Years), Period(7, TimeUnit.Years)
    corners = [vol.locate(1.4, 6.0), vol.locate(0.2, 0.5), vol.locate(9.0, 20.0), vol.locate(_TODAY + years[0], years[1])]
    assert [list(c) for c in corners] == expected["locate"]
    smile = vol.smile_section(2.2, 3.0)
    _close((smile.volatility(0.02), smile.shift(), smile.exercise_time()), expected["smile"])


def test_matrix_of_fixed_date_follows_its_quotes() -> None:
    quotes = _quotes(3, 3, 0.3, 0.02)
    vol = _matrix(quotes, moving=False)
    _check("fixed", vol)
    quotes[1][1].set_value(0.5)
    _check("fixed with another quote", vol)
    ObservableSettings().evaluation_date = _LATER
    _check("fixed later", vol)


def test_matrix_of_moving_date_follows_quotes_and_evaluation_date() -> None:
    quotes = _quotes(3, 3, 0.25, 0.015)
    vol = _matrix(quotes, shifts=_SHIFTS)
    _check("moving", vol)
    quotes[1][1].set_value(0.4)
    _check("moving with another quote", vol)
    ObservableSettings().evaluation_date = _LATER
    _check("moving later", vol)


def test_flat_matrix_follows_the_evaluation_date() -> None:
    vol = _matrix(_quotes(3, 3, 0.25, 0.015), flat=True, shifts=_SHIFTS)
    _check("flat", vol)
    ObservableSettings().evaluation_date = _LATER
    _check("flat later", vol)


def test_normal_matrix() -> None:
    _check("normal", _matrix(_numbers(3, 3, 0.01), volatility_type=VolatilityType.Normal))


def test_matrix_of_option_dates() -> None:
    dates = [_TODAY + 200, _TODAY + 700, _TODAY + 2000]
    _check("dates", _matrix(_numbers(3, 3, 0.2), moving=False, option_dates=dates))


def test_cube_follows_quotes_and_evaluation_date() -> None:
    curve = FlatForward.from_rate(_TODAY, 0.03, _DC)
    quotes = _quotes(9, 3, 0.03, 0.0005)
    cube = InterpolatedSwaptionVolatilityCube(
        atm_vol_structure=_matrix(_numbers(3, 3, 0.2), shifts=_numbers(3, 3, 0.03)),
        option_tenors=_OPTIONS,
        swap_tenors=_SWAPS,
        strike_spreads=[-0.01, 0.0, 0.01],
        vol_spreads=quotes,
        swap_index_base=EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), curve),
        short_swap_index_base=EuriborSwapIsdaFixA(Period(2, TimeUnit.Years), curve),
    )

    def check(name: str) -> None:
        _look(name, cube)
        smiles = iter(_CASES[f"smiles: {name}"])
        for d in (Date.from_ymd(5, Month.April, 2017), Date.from_ymd(17, Month.June, 2019)):
            for p in (Period(18, TimeUnit.Months), Period(7, TimeUnit.Years)):
                s = cube.smile_section(d, p)
                _close(
                    (
                        s.atm_level(), s.exercise_time(), s.min_strike(), s.max_strike(), s.shift(),
                        s.volatility(0.015), s.volatility(0.034), s.volatility(0.06),
                    ),
                    next(smiles),
                )

    assert cube.spread_vol(1, 2, 0) == quotes[5][0].value()
    check("cube")
    quotes[2][1].set_value(0.2)
    check("cube with another quote")
    ObservableSettings().evaluation_date = _LATER
    check("cube later")


class _Smile(SmileSection):
    """The smile of the probe. It has no volatility at a strike of minus its shift."""

    def __init__(self, atm: float, volatility_type: VolatilityType, shift: float) -> None:
        super().__init__(exercise_time=2.0, day_counter=_DC, volatility_type=volatility_type, shift=shift)
        self._atm: float = atm

    def min_strike(self) -> float:
        return -1.0

    def max_strike(self) -> float:
        return 1.0

    def atm_level(self) -> float:
        return self._atm

    def _volatility_impl(self, strike: float) -> float:
        qassert.require(strike > -self.shift(), "no volatility here")
        if self.volatility_type() == VolatilityType.Normal:
            return 0.006 + 0.05 * strike * strike
        return 0.2 + strike * strike


def _years(*n: int) -> list[Period]:
    return [Period(i, TimeUnit.Years) for i in n]


_TWO = _years(1, 2)


def _build(
    options: Sequence[Period],
    swaps: Sequence[Period],
    volatilities: Sequence[Sequence[float]],
    shifts: Sequence[Sequence[float]] | None = None,
) -> SwaptionVolatilityMatrix:
    return _matrix(volatilities, moving=False, option_tenors=options, swap_tenors=swaps, shifts=shifts)


def _dated(*days: int) -> SwaptionVolatilityMatrix:
    return _matrix(
        _numbers(2, 2, 0.2), moving=False, option_dates=[_TODAY + d for d in days], swap_tenors=_TWO
    )


def _section(strikes: Sequence[float], deviations: Sequence[float]) -> InterpolatedSmileSection:
    return InterpolatedSmileSection(
        exercise_time=2.0, strikes=strikes, std_devs=deviations, atm_level=0.03, interpolator=LinearInterpolation
    )


def _without_level() -> FlatSmileSection:
    return FlatSmileSection(volatility=0.2, exercise_time=2.0, day_counter=_DC)


_REFUSE: dict[str, Callable[[], object]] = {
    "option tenor of no length": lambda: _build(
        [Period(0, TimeUnit.Days), *_years(1)], _TWO, _numbers(2, 2, 0.2)
    ),
    "option tenors that decrease": lambda: _build(_years(2, 1), _TWO, _numbers(2, 2, 0.2)),
    "swap tenor below zero": lambda: _build(_TWO, _years(-1, 1), _numbers(2, 2, 0.2)),
    "swap tenors that do not increase": lambda: _build(
        _TWO, [*_years(1), Period(12, TimeUnit.Months)], _numbers(2, 2, 0.2)
    ),
    "swap tenor in weeks": lambda: _build(_TWO, [Period(6, TimeUnit.Weeks), *_years(1)], _numbers(2, 2, 0.2)),
    "rows of the volatilities": lambda: _build(_TWO, _TWO, _numbers(3, 2, 0.2)),
    "columns of the volatilities": lambda: _build(_TWO, _TWO, _numbers(2, 3, 0.2)),
    "rows of the shifts": lambda: _build(_TWO, _TWO, _numbers(2, 2, 0.2), _numbers(3, 2, 0.2)),
    "columns of the shifts": lambda: _build(_TWO, _TWO, _numbers(2, 2, 0.2), _numbers(2, 1, 0.2)),
    "one option tenor": lambda: _build(_years(1), _TWO, _numbers(1, 2, 0.2)),
    "one swap tenor": lambda: _build(_TWO, _years(1), _numbers(2, 1, 0.2)),
    "option date at the reference date": lambda: _dated(0, 100),
    "option dates that decrease": lambda: _dated(100, 90),
    "option dates": lambda: _dated(100, 190),
    "strikes that decrease": lambda: _section([0.02, 0.01], [0.2, 0.3]),
    "one strike": lambda: _section([0.01], [0.2]),
    "smile in the past": lambda: FlatSmileSection(
        exercise_date=_TODAY - 1, volatility=0.2, day_counter=_DC, reference_date=_TODAY
    ),
    "smile at a time in the past": lambda: FlatSmileSection(exercise_time=-0.5, volatility=0.2, day_counter=_DC),
    "volatility of another type without level": lambda: _without_level().volatility(
        0.03, VolatilityType.Normal, 0.0
    ),
    "option without level": lambda: _without_level().option_price(0.03),
    "vega without level": lambda: _without_level().vega(0.03),
    "vega of a normal smile": lambda: _Smile(0.03, VolatilityType.Normal, 0.0).vega(0.03),
}


@pytest.mark.parametrize("name", _REFUSE)
def test_refusals_match_cpp(name: str) -> None:
    message = "none"
    try:
        _REFUSE[name]()
    except LibraryException as e:
        message = str(e)
    assert message == _CASES[f"refused: {name}"]


def test_floating_smile_does_not_tell_its_observers() -> None:
    class Flag:
        up = False

        def update(self) -> None:
            self.up = True

    flag = Flag()
    smile = FlatSmileSection(exercise_date=_TODAY + 365, volatility=0.2, day_counter=_DC)
    smile.register_with(flag)
    ObservableSettings().evaluation_date = _LATER
    tolerance.tight(smile.exercise_time(), _CASES["floating smile"]["time"])
    assert flag.up is _CASES["floating smile"]["told"]


@pytest.mark.parametrize(
    ("name", "volatility_type", "shift"),
    [
        ("lognormal", VolatilityType.ShiftedLognormal, 0.0),
        ("shifted", VolatilityType.ShiftedLognormal, 0.02),
        ("normal", VolatilityType.Normal, 0.0),
    ],
)
def test_volatility_of_another_type(name: str, volatility_type: VolatilityType, shift: float) -> None:
    section = _Smile(0.03, volatility_type, shift)
    expected = _CASES[f"smile: {name}"]
    for k, row in zip((0.01, 0.028, 0.03, 0.05), expected["converted"], strict=True):
        _close(
            (
                section.volatility(k, VolatilityType.ShiftedLognormal, 0.0),
                section.volatility(k, VolatilityType.ShiftedLognormal, 0.03),
                section.volatility(k, VolatilityType.Normal, 0.0),
                section.volatility(k, VolatilityType.Normal, 0.01),
            ),
            row,
        )
    if volatility_type != VolatilityType.Normal:
        tolerance.tight(section.option_price(-shift), expected["at the shift"])
