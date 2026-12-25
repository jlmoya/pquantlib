"""The volatility, variance, shift and smile of every kind of swaption volatility structure.

Reference: ``migration-harness/cpp/probes/java/termstructures/volatility/swaption_vol_structure_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.interpolated_swaption_volatility_cube import (
    InterpolatedSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.spreaded_swaption_vol import SpreadedSwaptionVolatility
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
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
    c["name"]: c["expected"] for c in load("java/termstructures/volatility/swaption/vol/structure")["cases"]
}
_TODAY = Date.from_ymd(18, Month.March, 2024)
_REFERENCE = Date.from_ymd(20, Month.March, 2024)
_DC = Actual365Fixed()
_OPTIONS = [Period(n, TimeUnit.Years) for n in (1, 3, 5)]
_SWAPS = [Period(n, TimeUnit.Years) for n in (1, 5, 10)]


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    before = ObservableSettings().evaluation_date
    ObservableSettings().evaluation_date = _TODAY
    yield
    ObservableSettings().evaluation_date = before


def _matrix() -> SwaptionVolatilityMatrix:
    return SwaptionVolatilityMatrix(
        reference_date=_REFERENCE,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        option_tenors=_OPTIONS,
        swap_tenors=_SWAPS,
        volatilities=[[0.30 - 0.03 * i - 0.01 * j for j in range(3)] for i in range(3)],
        day_counter=_DC,
        shifts=[[0.010 + 0.002 * i + 0.001 * j for j in range(3)] for i in range(3)],
    )


def _cube(own_discount: bool) -> InterpolatedSwaptionVolatilityCube:
    forward = FlatForward.from_rate(_TODAY, 0.030, _DC)
    discount = FlatForward.from_rate(_TODAY, 0.055, _DC) if own_discount else None

    def index(years: int) -> EuriborSwapIsdaFixA:
        return EuriborSwapIsdaFixA(Period(years, TimeUnit.Years), forward, discount)

    return InterpolatedSwaptionVolatilityCube(
        atm_vol_structure=_matrix(),
        option_tenors=_OPTIONS,
        swap_tenors=_SWAPS,
        strike_spreads=[-0.01, 0.0, 0.01],
        vol_spreads=[[SimpleQuote(0.01 * j * j + 0.001 * i) for j in range(3)] for i in range(9)],
        swap_index_base=index(10),
        short_swap_index_base=index(2),
    )


_SURFACES: dict[str, Callable[[], SwaptionVolatilityStructure]] = {
    "constant": lambda: ConstantSwaptionVolatility(
        settlement_days=2, calendar=TARGET(), business_day_convention=BusinessDayConvention.Preceding,
        volatility=0.20, day_counter=_DC, shift=0.01,
    ),
    "constant_normal": lambda: ConstantSwaptionVolatility(
        reference_date=_REFERENCE, calendar=TARGET(), business_day_convention=BusinessDayConvention.Unadjusted,
        volatility=0.006, day_counter=_DC, volatility_type=VolatilityType.Normal,
    ),
    "matrix": _matrix,
    "spreaded": lambda: SpreadedSwaptionVolatility(_matrix(), SimpleQuote(0.015)),
    "cube": lambda: _cube(False),
    "cube_two_curves": lambda: _cube(True),
}

_DATE = Date.from_ymd(15, Month.September, 2026)
_FAR = Date.from_ymd(15, Month.September, 2031)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


# the option, the swap as a tenor and as a length, and whether extrapolation is allowed
_QUESTIONS: dict[str, tuple[Period | Date | float, Period, float, bool]] = {
    "option tenor": (Period(18, TimeUnit.Months), _years(7), 6.5, False),
    "option date": (_DATE, _years(7), 6.5, False),
    "option time": (2.25, _years(7), 6.5, False),
    "far date": (_FAR, _years(7), 6.5, False),
    "far date allowed": (_FAR, _years(7), 6.5, True),
    "far time": (7.5, _years(7), 6.5, False),
    "far swap": (_DATE, _years(120), 120.5, False),
    "far swap allowed": (_DATE, _years(12), 12.5, True),
    "no swap": (2.25, _years(0), 0.0, True),
    "past date": (Date.from_ymd(15, Month.March, 2024), _years(7), 6.5, True),
    "past time": (-0.5, _years(7), 6.5, True),
}


def _check(what: str, f: Callable[[], float], expected: float | str) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as e:
            f()
        assert str(e.value) == expected, what
    else:
        tolerance.tight(f(), expected, reason=what)


@pytest.mark.parametrize("question", _QUESTIONS)
@pytest.mark.parametrize("name", _SURFACES)
def test_answers_match_cpp(name: str, question: str) -> None:
    """Also what is refused, and where C++ forgets that extrapolation is allowed."""
    expected = _CASES[name]
    vol = _SURFACES[name]()
    option, tenor, length, extrapolate = _QUESTIONS[question]
    strike = 0.035
    for swap, kind in ((tenor, "tenor"), (length, "length")):
        how = f"{question}/{kind}"
        _check(f"volatility {how}", lambda s=swap: vol.volatility(option, s, strike, extrapolate),
               expected[f"volatility {how}"])
        _check(f"variance {how}", lambda s=swap: vol.black_variance(option, s, strike, extrapolate),
               expected[f"variance {how}"])
        _check(f"shift {how}", lambda s=swap: vol.shift(option, s, extrapolate), expected[f"shift {how}"])
        _check(f"smile {how}", lambda s=swap: vol.smile_section(option, s, extrapolate).volatility(strike),
               expected[f"smile {how}"])
        _check(f"smile time {how}", lambda s=swap: vol.smile_section(option, s, extrapolate).exercise_time(),
               expected[f"smile time {how}"])


@pytest.mark.parametrize("name", _SURFACES)
def test_limits_match_cpp(name: str) -> None:
    expected = _CASES[name]
    vol = _SURFACES[name]()
    assert vol.reference_date().serial_number() == expected["reference_date"]
    assert vol.max_date().serial_number() == expected["max_date"]
    tolerance.tight(vol.max_time(), expected["max_time"])
    tolerance.tight(vol.max_swap_length(), expected["max_swap_length"])
    assert int(vol.business_day_convention()) == expected["convention"]
    assert vol.option_date_from_tenor(Period(18, TimeUnit.Months)).serial_number() == expected["option_date"]


@pytest.mark.parametrize(("name", "own_discount"), [("strike_one_curve", False), ("strike_two_curves", True)])
def test_strikes_at_the_money_match_cpp(name: str, own_discount: bool) -> None:
    cube = _cube(own_discount)
    expected = iter(_CASES[name])
    for option in _OPTIONS:
        for swap in _SWAPS:
            tolerance.tight(cube.atm_strike(option, swap), next(expected))
