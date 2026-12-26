"""Stripped optionlets follow their inputs, and every optionlet structure gives a smile section as in C++."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_curve import CapFloorTermVolCurve
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.termstructures.volatility.optionlet.caplet_variance_curve import CapletVarianceCurve
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper import OptionletStripper
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_1 import OptionletStripper1
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_2 import OptionletStripper2
from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
    OptionletVolatilityStructure,
)
from pquantlib.termstructures.volatility.optionlet.spreaded_optionlet_vol import SpreadedOptionletVolatility
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet import StrippedOptionlet
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import StrippedOptionletAdapter
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_base import StrippedOptionletBase
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = load("v143/ts/optionletsmile")
_TODAY = Date.from_ymd(15, Month.January, 2026)
_LATER = {"date": Date.from_ymd(10, Month.March, 2026), "next_date": Date.from_ymd(11, Month.March, 2026)}
_STRIKES = (0.005, 0.01, 0.018, 0.03, 0.044, 0.07)
_DC = Actual365Fixed()
_LOGNORMAL, _NORMAL = VolatilityType.ShiftedLognormal, VolatilityType.Normal
_CONTAINERS = {
    "two_strikes": ([0.01, 0.04], False, _LOGNORMAL, 0.0, 1.0),
    "three_strikes": ([0.01, 0.03, 0.05], False, _LOGNORMAL, 0.02, 1.0),
    "five_strikes": ([0.01, 0.02, 0.03, 0.04, 0.06], False, _NORMAL, 0.0, 0.04),
    "by_date": ([0.01, 0.02, 0.03, 0.04], True, _LOGNORMAL, 0.0, 1.0),
}
_ANCHOR: dict[str, Any] = {
    "calendar": TARGET(),
    "business_day_convention": BusinessDayConvention.Following,
    "day_counter": _DC,
}


def _quotes(rows: int, columns: int, scale: float = 1.0, slope: float = 1.0) -> list[list[SimpleQuote]]:
    return [
        [
            SimpleQuote(scale * (0.24 + slope * (-0.012 * i + 0.002 * (i * i)) - 0.02 * j + 0.006 * (j * j)))
            for j in range(columns)
        ]
        for i in range(rows)
    ]


def _value(f: Callable[[], float], expected: float | str | None) -> None:
    """``throws`` is an error in C++, and null is its null or a NaN."""
    if expected == "throws":
        with pytest.raises(LibraryException):
            f()
    elif expected is None:
        assert math.isnan(f())
    else:
        assert isinstance(expected, float)
        tight(f(), expected)


def _smile(get: Callable[[], SmileSection], cpp: dict[str, Any] | str) -> None:
    if isinstance(cpp, str):
        with pytest.raises(LibraryException):
            get()
        return
    s = get()
    tight(s.exercise_time(), cpp["exercise_time"])
    assert s.volatility_type().name == cpp["volatility_type"]
    assert s.shift() == cpp["shift"]
    assert s.day_counter().name() == cpp["day_counter"]
    _value(s.atm_level, cpp["atm_level"])
    _value(lambda: s.option_price(0.03), cpp["option_price"])
    for k, vol, variance in zip(_STRIKES, cpp["volatilities"], cpp["variances"], strict=True):
        _value(lambda k=k: s.volatility(k), vol)
        _value(lambda k=k: s.variance(k), variance)


def _structure(v: OptionletVolatilityStructure, cpp: dict[str, Any]) -> None:
    assert v.reference_date().serial_number() == cpp["reference_date"]
    assert v.max_date().serial_number() == cpp["max_date"]
    for t, k, vol in cpp["volatilities"]:
        _value(lambda t=t, k=k: v.volatility(t, k, True), vol)
    _smile(lambda: v.smile_section(1.3, True), cpp["smile_at_1.3"])
    _smile(lambda: v.smile_section(0.0, True), cpp["smile_at_0"])
    _smile(lambda: v.smile_section(Period(18, TimeUnit.Months), True), cpp["smile_at_18_months"])
    _smile(lambda: v.smile_section(v.reference_date() + 400, True), cpp["smile_after_400_days"])
    _smile(lambda: v.smile_section(40.0), cpp["smile_at_40_years"])


def _list(actual: Sequence[float], expected: Sequence[float]) -> None:
    for value, cpp in zip(actual, expected, strict=True):
        tight(value, cpp)


def _container(s: StrippedOptionletBase, cpp: dict[str, Any]) -> None:
    for i, (strikes, vols) in enumerate(zip(cpp["strikes"], cpp["volatilities"], strict=True)):
        _list(s.optionlet_strikes(i), strikes)
        _list(s.optionlet_volatilities(i), vols)
    assert [d.serial_number() for d in s.optionlet_fixing_dates()] == cpp["fixing_dates"]
    _list(s.optionlet_fixing_times(), cpp["fixing_times"])
    _list(s.atm_optionlet_rates(), cpp["atm_rates"])


def _state(s: StrippedOptionletBase, adapter: StrippedOptionletAdapter, cpp: dict[str, Any] | str) -> None:
    if isinstance(cpp, str):
        with pytest.raises(LibraryException):
            s.optionlet_volatilities(0)
        return
    _container(s, cpp["container"])
    _structure(adapter, cpp["adapter"])


def _stripped(
    dates: Sequence[Date], strikes: Sequence[float] | Sequence[Sequence[float]], rows: int, columns: int
) -> StrippedOptionlet:
    return StrippedOptionlet(
        settlement_days=0,
        ibor_index=Euribor(Period(6, TimeUnit.Months)),
        optionlet_dates=dates,
        strikes=strikes,
        optionlet_volatilities=_quotes(rows, columns),
        **_ANCHOR,
    )


@pytest.mark.parametrize("name", list(_CONTAINERS))
def test_container_and_adapter_follow_their_inputs(name: str, subtests: pytest.Subtests) -> None:
    strikes, by_date, volatility_type, shift, scale = _CONTAINERS[name]
    ObservableSettings().evaluation_date = _TODAY
    rate, quotes = SimpleQuote(0.028), _quotes(3, len(strikes), scale)
    index = Euribor(Period(6, TimeUnit.Months), FlatForward(reference_date=_TODAY, forward=rate, day_counter=_DC))
    s = StrippedOptionlet(
        settlement_days=2,
        ibor_index=index,
        optionlet_dates=[
            Date.from_ymd(15, Month.July, 2026),
            Date.from_ymd(15, Month.January, 2027),
            Date.from_ymd(17, Month.January, 2028),
        ],
        strikes=[[k + 0.003 * i for k in strikes] for i in range(3)] if by_date else strikes,
        optionlet_volatilities=quotes,
        volatility_type=volatility_type,
        displacement=shift,
        **_ANCHOR,
    )
    adapter = StrippedOptionletAdapter(s)
    assert adapter.optionlet_stripper() is None
    changes: dict[str, Callable[[], object]] = {
        "start": lambda: None,
        "quote": lambda: quotes[1][1].set_value(0.3 * scale),
        "rate": lambda: rate.set_value(0.035),
        "date": lambda: setattr(ObservableSettings(), "evaluation_date", _LATER["date"]),
    }
    for state, change in changes.items():
        change()
        with subtests.test(state):
            _state(s, adapter, _REF["containers"][name][state])


def test_a_stripper_discounts_on_the_curve_of_its_index_if_the_link_has_none() -> None:
    ObservableSettings().evaluation_date = _TODAY
    surface = CapFloorTermVolSurface(
        settlement_days=0,
        option_tenors=[Period(i, TimeUnit.Years) for i in (1, 2, 3)],
        strikes=[0.01, 0.02, 0.03, 0.04],
        volatilities=_quotes(3, 4, slope=0.2),
        **_ANCHOR,
    )
    index = Euribor(Period(6, TimeUnit.Months), FlatForward(reference_date=_TODAY, forward=0.028, day_counter=_DC))
    plain = OptionletStripper1(surface, index)
    linked = OptionletStripper1(surface, index, discount_curve=RelinkableYieldTermStructure())
    assert [linked.optionlet_volatilities(i) for i in range(linked.optionlet_maturities())] == [
        plain.optionlet_volatilities(i) for i in range(plain.optionlet_maturities())
    ]


@pytest.mark.parametrize("name", ["first", "second"])
def test_strippers_follow_their_inputs(name: str, subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    rate, atm, quotes = SimpleQuote(0.028), SimpleQuote(0.21), _quotes(3, 4, slope=0.2)
    curve = FlatForward(reference_date=_TODAY, forward=rate, day_counter=_DC)
    surface = CapFloorTermVolSurface(
        settlement_days=0,
        option_tenors=[Period(i, TimeUnit.Years) for i in (1, 2, 3)],
        strikes=[0.01, 0.02, 0.03, 0.04],
        volatilities=quotes,
        **_ANCHOR,
    )
    first = OptionletStripper1(surface, Euribor(Period(6, TimeUnit.Months), curve))
    s: OptionletStripper = first
    if name == "second":
        s = OptionletStripper2(
            optionlet_stripper_1=first,
            atm_cap_floor_term_vol_curve=CapFloorTermVolCurve(
                settlement_days=0,
                option_tenors=[Period(i, TimeUnit.Years) for i in (1, 2)],
                vols=[SimpleQuote(0.22), atm],
                **_ANCHOR,
            ),
        )
    adapter = StrippedOptionletAdapter(s)
    assert adapter.optionlet_stripper() is s
    changes: dict[str, Callable[[], object]] = {
        "start": lambda: None,
        "quote": lambda: quotes[1][1].set_value(0.228),
        "atm_quote": lambda: atm.set_value(0.23),
        "rate": lambda: rate.set_value(0.031),
        "date": lambda: setattr(ObservableSettings(), "evaluation_date", _LATER["date"]),
        "next_date": lambda: setattr(ObservableSettings(), "evaluation_date", _LATER["next_date"]),
    }
    for state, change in changes.items():
        change()
        with subtests.test(state):
            _state(s, adapter, _REF["strippers"][name][state])


def test_smile_sections_of_the_other_structures(subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    spread = SimpleQuote(-0.05)
    adapter = StrippedOptionletAdapter(
        StrippedOptionlet(
            settlement_days=0,
            ibor_index=Euribor(Period(6, TimeUnit.Months)),
            optionlet_dates=[_TODAY + 180, _TODAY + 700],
            strikes=[0.01, 0.02, 0.03, 0.05],
            optionlet_volatilities=_quotes(2, 4),
            displacement=0.01,
            **_ANCHOR,
        )
    )
    structures: dict[str, OptionletVolatilityStructure] = {
        "constant": ConstantOptionletVolatility(
            reference_date=_TODAY,
            volatility=0.2,
            volatility_type=_NORMAL,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.Following,
            day_counter=Actual360(),
        ),
        "constant_moving": ConstantOptionletVolatility(
            settlement_days=2, volatility=0.2, displacement=0.01, **_ANCHOR
        ),
        "variance_curve": CapletVarianceCurve(
            reference_date=_TODAY,
            dates=[_TODAY + 200, _TODAY + 600, _TODAY + 1500],
            caplet_vol_curve=[0.2, 0.22, 0.19],
            day_counter=_DC,
            volatility_type=_NORMAL,
        ),
        "spreaded": SpreadedOptionletVolatility(adapter, spread),
    }
    held = structures["spreaded"].smile_section(1.3, True)
    with subtests.test("spreaded_held"):
        _smile(lambda: held, _REF["structures"]["spreaded_held"])
    spread.set_value(-0.3)
    with subtests.test("spreaded_below_zero"):
        _smile(lambda: held, _REF["structures"]["spreaded_below_zero"])
    spread.set_value(0.01)
    for name, v in structures.items():
        cpp, late = _REF["structures"][name], v.reference_date() + 400
        with subtests.test(name):
            _smile(lambda v=v: v.smile_section(1.3, True), cpp["smile_at_1.3"])
            _smile(lambda v=v, late=late: v.smile_section(late, True), cpp["smile_after_400_days"])
            _smile(lambda v=v: v.smile_section(200.0), cpp["smile_at_200_years"])
            _value(
                lambda v=v, late=late: float(v.smile_section(late, True).reference_date().serial_number()),
                cpp["reference_date_after_400_days"],
            )


def test_checks_are_those_of_cpp(subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    two, k = [_TODAY + 100, _TODAY + 300], [0.01, 0.02]

    def built(
        dates: Sequence[Date], strikes: Sequence[Sequence[float]], rows: int, columns: int, evaluate: bool = False
    ) -> bool:
        try:
            adapter = StrippedOptionletAdapter(_stripped(dates, strikes, rows, columns))
            if evaluate:
                adapter.volatility(0.5, 0.01, True)
        except LibraryException:
            return False
        return True

    results = {
        "good": built(two, [k, k], 2, 2, True),
        "no_dates": built([], [], 0, 2),
        "rows": built(two, [k, k], 3, 2),
        "columns": built(two, [k, k], 2, 3),
        "strike_rows": built(two, [k], 2, 2),
        "equal_strikes": built(two, [k, [0.02, 0.02]], 2, 2),
        "equal_dates": built([_TODAY + 100, _TODAY + 100], [k, k], 2, 2),
        "first_date_today": built([_TODAY, _TODAY + 100], [k, k], 2, 2),
        "one_strike": built(two, [[0.01], [0.01]], 2, 1),
        "one_strike_evaluated": built(two, [[0.01], [0.01]], 2, 1, True),
        "one_date": built([_TODAY + 100], [k], 1, 2),
        "one_date_evaluated": built([_TODAY + 100], [k], 1, 2, True),
    }
    assert results.keys() == _REF["throws"].keys()
    for name, ok in results.items():
        with subtests.test(name):
            assert ok is not _REF["throws"][name]


def test_strikes_outside_the_container_are_refused() -> None:
    ObservableSettings().evaluation_date = _TODAY
    s = _stripped([_TODAY + 100, _TODAY + 300], [0.01, 0.02], 2, 2)
    for get in (s.optionlet_strikes, s.optionlet_volatilities):
        with pytest.raises(LibraryException, match=r"index \(2\) must be less than"):
            get(2)
